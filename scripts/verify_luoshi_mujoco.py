#!/usr/bin/env python3
"""Reproducible AR5 model acceptance; writes machine evidence and Markdown."""

import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from fetch_luoshi_assets import verify_assets
from luoshi_sim.model import robot_xml, source, urdf_fk
from luoshi_sim.controller import DualController, pose, solve_ik
from luoshi_sim.scene import build_scene
from luoshi_sim.env import DualInsertionEnv, ScriptedExpert, identity
from luoshi_sim.layout import LAYOUT, BASES, BASE_ROTATIONS, TASK_CENTER

REPORT_DIR = ROOT / 'docs/reports/luoshi/pedestal-20261024'


def report_stage(output, name, title, description, result):
    output.mkdir(parents=True, exist_ok=True)
    (output / f'{name}.json').write_text(json.dumps(result, indent=2) + '\n')
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    path = REPORT_DIR / f'{name}.md'
    path.write_text(f'# {title}\n\n{description}\n\n```json\n' +
                    json.dumps(result, indent=2) + '\n```\n')


def verify_scene(output):
    import imageio.v2 as imageio
    env = DualInsertionEnv()
    obs, _ = env.reset(seed=101)
    output.mkdir(parents=True, exist_ok=True)
    # Show the actual mounting topology independently of the task posture.
    zero = mujoco.MjData(env.model)
    mujoco.mj_forward(env.model, zero)
    renderer = mujoco.Renderer(env.model, width=960, height=720)
    renderer.update_scene(zero, camera='mount_front')
    imageio.imwrite(output / 'mount-zero.png', renderer.render())
    renderer.close()
    assert env.observation_space.contains(obs)
    imageio.imwrite(output / 'scene.png', env.render())
    imageio.imwrite(output / 'closeup.png', env.render('closeup'))
    for key in env.image_keys:
        assert obs[key].std() > 10 and np.unique(obs[key]).size > 100
        imageio.imwrite(output / f'{key}.png', env.render(key, 512, 512))
    start = env.data.qpos.copy()
    expert = ScriptedExpert()
    frames = 0
    with imageio.get_writer(output / 'expert-rollout.mp4', fps=20, codec='libx264', quality=8) as writer:
        for _ in range(env.max_steps):
            writer.append_data(np.concatenate([env.render('overview', 640, 480),
                                               env.render('closeup', 640, 480)], axis=1))
            frames += 1
            _, _, terminated, truncated, info = env.step(expert.action(env))
            if terminated or truncated:
                break
        for _ in range(10):
            writer.append_data(np.concatenate([env.render('overview', 640, 480),
                                               env.render('closeup', 640, 480)], axis=1))
            frames += 1
    assert info['success'] and np.max(np.abs(start - env.data.qpos)) > .01
    imageio.imwrite(output / 'inserted-closeup.png', env.render('closeup'))
    result = dict(status='passed', identity=identity(), cameras=list(env.image_keys),
        observations={k: list(v.shape) for k, v in obs.items()}, frames=frames, fps=20,
        expert_success=info['success'], final_geometry=info['geometry'],
        screenshot=str(output / 'scene.png'), video=str(output / 'expert-rollout.mp4'))
    env.close()
    report_stage(output, '02-scene', '阶段 2：双臂场景与真实渲染',
        '检查通过。视频是逐步积分的 MuJoCo 专家控制 rollout，非 AI 生成、非灰色 mock。'
        '左右腕相机及场景相机均输出实际 RGB。中央立柱双臂按用户提供的 1.3 m 高度、8 cm 原点间距建立；'
        '横向安装旋转、法兰绕轴角、左右身份及立柱/桌子其他尺寸仍为照片近似；'
        '夹爪采用官方 AG95 CAD（现场型号 AG-160-95-W-S），固定指关节预持；'
        '工具 TCP、夹指及夹持摩擦尚未实测。旧 layout.notes 中的型号说明属于历史元数据，以当前 identity 为准。'
        '插座由四面墙和底面构成，保留真实孔隙。复验：`python scripts/verify_luoshi_mujoco.py --stage scene`。', result)
    return result


def verify_task(output):
    env = DualInsertionEnv(images=False)
    records = []
    for seed in range(200, 220):
        obs, _ = env.reset(seed=seed)
        expert = ScriptedExpert()
        for _ in range(env.max_steps):
            obs, reward, term, trunc, info = env.step(expert.action(env))
            assert np.isfinite(reward) and env.observation_space.contains(obs)
            if term or trunc:
                break
        records.append(dict(seed=seed, success=info['success'], steps=env.steps,
                            failure=info['failure'], geometry=info['geometry']))
    assert all(r['success'] for r in records)
    # A zero-action time limit is NOT terminal and retains bootstrap.
    env.max_steps = 2
    env.reset(seed=901, options={'spread': 0})
    env.step(np.zeros(12))
    _, _, term, trunc, info = env.step(np.zeros(12))
    assert not term and trunc and info['bootstrap_mask'] == 1 and not info['success']
    try:
        env.step(np.zeros(12))
        raise AssertionError('Stepping after timeout was accepted')
    except RuntimeError:
        pass
    # Deliberately push the plug into the solid socket wall, not the opening.
    env.max_steps = 120
    env.reset(seed=902, options={'spread': 0})
    force = 0.
    success = False
    for _ in range(100):
        p, r = pose(env.data, 'left_tcp')
        target = TASK_CENTER + np.array([.004, .003, 0.])
        a = np.zeros(12)
        a[:3] = np.clip((target - p) / .006, -.3, .3)
        a[3:6] = np.clip(Rotation.from_matrix(
            Rotation.from_euler('y', np.pi/2).as_matrix() @ r.T).as_rotvec() / .035, -.3, .3)
        _, _, term, trunc, info = env.step(a)
        force = max(force, info['peak_contact_force_n'])
        success |= info['success']
        if term or trunc:
            break
    assert force > .1 and not success, (force, info)
    result = dict(status='passed', identity=identity(), expert_successes=sum(r['success'] for r in records),
        expert_episodes=len(records), episodes=records, timeout_truncated=True,
        timeout_bootstrap_mask=1, wall_collision_peak_n=force, wall_collision_success=success,
        action_dim=12, state_dim=105, physics_hz=500, policy_hz=20)
    env.close()
    report_stage(output, '03-task', '阶段 3：控制、接触与插入任务',
        '12 维世界坐标 Cartesian delta，经 DLS IK、限速关节参考与限力矩 PD 执行；'
        '每次动作积分 25 × 2 ms，不在 step 中写 qpos。105 维状态使用各臂基座坐标与左右 TCP 相对位姿。'
        '成功要求矩形轴包络过孔、深度 12–19 mm、位置/角度误差门限和连续 4 步驻留。'
        '几何自动标签来自仿真真值，不能当实机视觉分类器。奖励为势函数差、步长代价和终局奖惩；'
        '超时仅 truncated，成功/碰撞失败才 terminated。接触峰值逐物理子步检查。'
        '复验：`python scripts/verify_luoshi_mujoco.py --stage task`。', result)
    return result


def verify_model(output):
    manifest = verify_assets()
    root, _, _ = robot_xml()
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    assert (model.nq, model.nv, model.nu, model.nmesh) == (14, 14, 14, 16)
    rng = np.random.default_rng(1024)
    fk_errors, rotation_errors, jac_errors = [], [], []
    jp, jr = np.zeros((3, 14)), np.zeros((3, 14))
    for _ in range(100):
        data.qpos[:] = rng.uniform(model.jnt_range[:, 0] + .05, model.jnt_range[:, 1] - .05)
        mujoco.mj_forward(model, data)
        for k, side in enumerate(('left', 'right')):
            sl = slice(k * 7, (k + 1) * 7)
            frame = urdf_fk(side, data.qpos[sl])
            p, r = pose(data, f'{side}_flange')
            fk_errors.append(np.linalg.norm(frame[:3, 3] - p))
            rotation_errors.append(np.linalg.norm(frame[:3, :3] - r))
            mujoco.mj_jacSite(model, data, jp, jr, model.site(f'{side}_flange').id)
            for j in range(7):
                q = data.qpos[sl].copy()
                q[j] += 1e-6
                plus = urdf_fk(side, q)
                q[j] -= 2e-6
                minus = urdf_fk(side, q)
                numeric = np.r_[(plus[:3, 3] - minus[:3, 3]) / 2e-6,
                    Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / 2e-6]
                jac_errors.append(np.max(np.abs(numeric - np.r_[jp[:, k * 7 + j], jr[:, k * 7 + j]])))
    for side in ('left', 'right'):
        tree = source(side)
        for link in tree.findall('link'):
            inertial = link.find('inertial')
            if inertial is None or float(inertial.find('mass').get('value')) == 0:
                continue
            label = link.get('name').rsplit('_', 1)[-1]
            body = model.body(f'{side}_{label}')
            assert abs(body.mass[0] - float(inertial.find('mass').get('value'))) < 1e-10
            assert np.all(body.inertia > 0)
        for index, joint in enumerate(j for j in tree.findall('joint') if j.get('type') == 'revolute'):
            limit = joint.find('limit')
            np.testing.assert_allclose(model.joint(f'{side}_joint{index+1}').range,
                                       [float(limit.get('lower')), float(limit.get('upper'))])
    assert max(fk_errors) < 1e-9 and max(rotation_errors) < 1e-9 and max(jac_errors) < 1e-7
    # Full scene, gravity-compensated PD, then a bounded joint movement.
    model = mujoco.MjModel.from_xml_string(build_scene())
    data = mujoco.MjData(model)
    for k, side in enumerate(('left', 'right')):
        data.qpos[k*7:k*7+7] = solve_ik(model, side, TASK_CENTER + np.array([-.065 if k == 0 else 0., 0., 0.]),
            Rotation.from_euler('y', np.pi/2 if k == 0 else -np.pi/2).as_matrix())
    mujoco.mj_forward(model, data)
    controller = DualController(model, data)
    q0 = data.qpos.copy()
    max_speed = 0.
    for _ in range(2500):
        controller.update()
        mujoco.mj_step(model, data)
        max_speed = max(max_speed, float(np.max(np.abs(data.qvel))))
    hold_error = float(np.max(np.abs(data.qpos - q0)))
    assert hold_error < 1e-4 and data.ncon == 0
    controller.qref[[0, 7]] += .04
    for _ in range(1000):
        controller.update()
        mujoco.mj_step(model, data)
    motion_error = float(np.max(np.abs(data.qpos - controller.qref)))
    assert motion_error < .001 and np.isfinite(data.qpos).all()
    assert not any(w.number for w in data.warning)
    assert np.allclose(BASE_ROTATIONS['left'][:, 2], [-1, 0, 0])
    assert np.allclose(BASE_ROTATIONS['right'][:, 2], [1, 0, 0])
    assert np.isclose(np.linalg.norm(BASES['left'] - BASES['right']), .08)
    result = dict(status='passed', mujoco=mujoco.__version__, source_commit=manifest['commit'],
        mounting=LAYOUT, base_separation_m=float(np.linalg.norm(BASES['left']-BASES['right'])),
        verified_assets=len(manifest['files']), nq=model.nq, nu=model.nu, meshes=model.nmesh,
        poses_per_arm=100, fk_max_m=max(fk_errors), rotation_matrix_max=max(rotation_errors),
        jacobian_max_error=max(jac_errors), hold_seconds=5, hold_max_joint_error_rad=hold_error,
        motion_max_joint_error_rad=motion_error, warnings=0,
        hardware_variant_verified=False, gripper='AG-160-95-W-S / official AG95 CAD / fixed preheld')
    output.mkdir(parents=True, exist_ok=True)
    (output / 'stage1-model.json').write_text(json.dumps(result, indent=2) + '\n')
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = REPORT_DIR / '01-model.md'
    report.write_text('# 阶段 1：官方 AR5 模型导入与检查\n\n'
        '结论：候选模型检查通过；尚未完成与现场 W4C1C5 的机械参数核对。\n\n'
        '来源：[RokaeRobot/rokae_ros2](https://github.com/RokaeRobot/rokae_ros2/tree/' + manifest['commit'] + ')，Apache-2.0。'
        '使用 W4C4A2 左右臂的原始关节、质量、惯量和 STL，保留 0.001 网格单位换算。'
        '转换代码不执行 ROS/xacro 插件。缓存不入 Git，source.json 固定文件哈希。\n\n'
        '碰撞采用各链节网格的凸包；相邻及隔一个链节的接触被排除，以处理复合腕部壳体重叠。'
        '跨臂及其他非邻接自碰撞保留。这是碰撞近似，未做 CAD 分解标定。\n\n'
        '```json\n' + json.dumps(result, indent=2) + '\n```\n\n'
        '复验：`PYTHONPATH=serl_robot_infra MUJOCO_GL=egl python scripts/verify_luoshi_mujoco.py`。'
        '在 hilserl Python 3.10 环境运行。完整 JSON：`' + str(output / 'stage1-model.json') + '`。\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/luoshi_mujoco/pedestal-20261024')
    parser.add_argument('--report-dir', type=Path, default=REPORT_DIR)
    parser.add_argument('--stage', choices=('model', 'scene', 'task', 'all'), default='model')
    args = parser.parse_args()
    REPORT_DIR = args.report_dir
    for name, function in [('model', verify_model), ('scene', verify_scene), ('task', verify_task)]:
        if args.stage in (name, 'all'):
            print(json.dumps(function(args.output), indent=2))

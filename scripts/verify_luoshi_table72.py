#!/usr/bin/env python3
"""Check measured tabletop height, parked arm, fixed socket and insertion physics."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

import imageio.v2 as imageio
import numpy as np
from luoshi_sim.controller import pose
from luoshi_sim.env import identity
from luoshi_sim.table_task import TASK, TableInsertionEnv, TableExpert
from fetch_luoshi_assets import verify_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/luoshi_mujoco/cad-cameras-20261025')
    parser.add_argument('--report-dir', type=Path, default=ROOT / 'docs/reports/luoshi/cad-cameras-20261025')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    verify_assets()
    env = TableInsertionEnv(images=False)
    outcomes, max_right_drift = [], 0.
    try:
        top = env.model.geom('table').pos[2] + env.model.geom('table').size[2]
        assert abs(top-.72) < 1e-12
        env.reset(seed=901, options={'spread': 0})
        q0 = env.data.qpos[7:].copy()
        _, _, _, _, info = env.step(np.r_[np.zeros(6), np.ones(6)])
        np.testing.assert_array_equal(info['executed_action'][6:], np.zeros(6))
        assert np.max(np.abs(env.data.qpos[7:]-q0)) < 1e-10
        for seed in range(200, 220):
            env.reset(seed=seed)
            socket = env.data.site('socket_mouth').xpos.copy()
            right = env.data.qpos[7:].copy()
            if seed == 200:
                imageio.imwrite(args.output / 'scene.png', env.render())
                imageio.imwrite(args.output / 'closeup.png', env.render('closeup'))
                for key in env.image_keys:
                    frame = env.render(key, 128, 128)
                    assert frame.std() > 5
                    imageio.imwrite(args.output / f'{key}.png', frame)
            expert = TableExpert()
            writer = imageio.get_writer(args.output / 'expert-rollout.mp4', fps=20,
                codec='libx264', quality=8) if seed == 200 else None
            try:
                for _ in range(env.max_steps):
                    if writer:
                        writer.append_data(np.concatenate([env.render('overview', 640, 480),
                                                           env.render('closeup', 640, 480)], axis=1))
                    _, _, term, trunc, info = env.step(expert.action(env))
                    np.testing.assert_array_equal(env.data.site('socket_mouth').xpos, socket)
                    max_right_drift = max(max_right_drift, float(np.max(np.abs(env.data.qpos[7:] - right))))
                    if term or trunc:
                        break
            finally:
                if writer:
                    writer.close()
            outcomes.append(dict(seed=seed, steps=env.steps, success=info['success'], failure=info['failure']))
        assert all(r['success'] for r in outcomes)
        assert max_right_drift < 1e-10
        env.reset(seed=902, options={'spread': 0})
        peak = 0.
        for _ in range(100):
            p, _ = pose(env.data, 'left_tcp')
            a = np.zeros(12)
            a[:3] = np.clip((np.array(TASK['socket_mouth_world_m']) + [.009, 0, .012] - p) / .006, -.3, .3)
            _, _, term, trunc, info = env.step(a)
            peak = max(peak, info['peak_contact_force_n'])
            assert not info['success']
            if term or trunc:
                break
        assert peak > .1
        env.max_steps = 1
        env.reset(seed=903)
        _, _, term, trunc, info = env.step(np.zeros(12))
        assert trunc and not term and info['bootstrap_mask'] == 1
        result = dict(status='passed', identity=identity('table72'), config=TASK,
            actual_tabletop_m=float(top), socket_mouth_m=TASK['socket_mouth_world_m'],
            expert_successes=sum(r['success'] for r in outcomes), expert_episodes=len(outcomes),
            outcomes=outcomes, max_right_joint_drift_rad=max_right_drift,
            inactive_action_mask_verified=True, socket_position_constant=True,
            collision_peak_n=peak, wall_collision_false_success=False, timeout_truncated=True,
            policy_action_dim=6, archived_executed_action_dim=12, images='actual MuJoCo RGB')
        (args.output / 'physics.json').write_text(json.dumps(result, indent=2) + '\n')
        directory = args.report_dir
        directory.mkdir(parents=True, exist_ok=True)
        (directory / '01-physics.md').write_text('# 72 cm 桌面母口：物理检查\n\n'
            '桌面上表面严格为 0.72 m；母口朝上固定，孔口为 0.75 m（夹具高 30 mm 是明确假设）。'
            '左臂预持公头，右臂保持停放。学习策略为 6D，执行和归档扩展为 12D，右臂 6D 恒零；'
            'critic 无需为不执行的右臂动作学习价值。场景继承 1.3 m / 8 cm 中央立柱。\n\n'
            '```json\n' + json.dumps(result, indent=2) + '\n```\n')
        print(json.dumps(result, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()

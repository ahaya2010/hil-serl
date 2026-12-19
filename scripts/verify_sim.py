#!/usr/bin/env python3
"""P1 physics acceptance: FR3 assets, views, response, contact and stability."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['p1', 'p2'], default='p2')
    parser.add_argument('--episodes', type=int, default=20, help='P2 independent L1 reset seeds')
    parser.add_argument('--exp-name', default='nubelax_sim', choices=['nubelax_sim'])
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--render-backend', choices=['egl', 'glfw'], default='egl')
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1000:
        parser.error('P1 acceptance requires at least 1000 stability steps')
    if args.phase == 'p2':
        if args.episodes < 20:
            parser.error('P2 acceptance requires at least 20 seeds')
        from verify_sim_p2 import run
        return run(args)
    args.run_dir.mkdir(parents=True, exist_ok=False)
    os.environ['MUJOCO_GL'] = args.render_backend
    os.environ.setdefault('MPLBACKEND', 'Agg')
    from nubelax_sim.env import FR3PhysicsEnv
    from nubelax_sim.controller import rotation_error
    from scipy.spatial.transform import Rotation
    from PIL import Image
    import imageio.v2 as imageio
    import matplotlib.pyplot as plt

    run = args.run_dir.resolve()
    report = {'phase': 'P1', 'status': 'failed', 'checks': {},
              'started_utc': datetime.now(timezone.utc).isoformat(),
              'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'scope': 'FR3 simulation physics only; P2 task and shared schema not accepted here'}
    env = None
    start = time.monotonic()

    def check(name, detail):
        report['checks'][name] = detail
        print('PASS', name, detail, flush=True)

    def row(info):
        return np.r_[info['simulation_time'], info['tip_position'], info['wrench'], info['peak_force']]

    def target_action(target, speed=.2):
        pos, rot = env.controller.pose()
        error = rotation_error(Rotation.from_euler('x', np.pi).as_matrix(), rot)
        return np.r_[np.clip((target - pos) / .002, -speed, speed),
                     np.clip(error / .02, -.2, .2)]

    try:
        subprocess.run([sys.executable, str(ROOT / 'scripts/fetch_sim_assets.py'), '--check-only'], check=True)
        env = FR3PhysicsEnv(render_backend=args.render_backend)
        report.update(config=env.config, mujoco_version=env.mj.__version__,
                      source=json.loads((ROOT / 'serl_robot_infra/nubelax_sim/assets/source.json').read_text()))
        (run / 'scene.xml').write_text(env.scene_xml)
        (run / 'config.json').write_text(json.dumps(env.config, indent=2) + '\n')
        (run / 'dirty.patch').write_bytes(subprocess.check_output(['git', 'diff', '--binary'], cwd=ROOT))
        assert env.model.nv == env.model.nu == 7
        assert np.all(env.model.actuator_gainprm[:, 0] == 1)
        assert np.all(env.model.actuator_biasprm == 0)
        check('fr3_torque_model', {'dof': 7, 'actuators': 7, 'default_position_servos_removed': True})
        obs, info = env.reset(seed=0)
        assert env.observation_space.contains(obs)
        for camera in env.config['camera_keys']:
            frame = env.render_camera(camera)
            assert frame.shape == (480, 640, 3) and frame.dtype == np.uint8 and frame.std() > 10
            Image.fromarray(frame).save(run / f'{camera}.png')
        check('dual_rgb_render', {k: list(v.shape) for k, v in obs.items()})
        # Six separate positive increments, starting from the same settled state.
        responses = []
        for axis in range(6):
            env.reset(seed=0)
            p0, r0 = env.controller.pose()
            action = np.zeros(6); action[axis] = .5
            env.step(action)
            p1, r1 = env.controller.pose()
            response = np.r_[p1 - p0, rotation_error(r1, r0)]
            assert response[axis] > (1e-5 if axis < 3 else 1e-4), (axis, response)
            responses.append(response.tolist())
        check('six_axis_positive_response', responses)
        env.reset(seed=0)
        initial, _ = env.controller.pose()
        target = initial + [.001, 0, 0]
        free_rows = []
        for _ in range(40):
            _, _, terminated, truncated, info = env.step(target_action(target, .5))
            assert not (terminated or truncated)
            free_rows.append(np.r_[info['simulation_time'], env.controller.pose()[0], info['wrench']])
        free = np.asarray(free_rows)
        assert .0005 < free[-1, 1] - initial[0] < .0015
        np.savetxt(run / 'free_step.csv', free, delimiter=',',
                   header='time,tcp_x,tcp_y,tcp_z,fx,fy,fz,tx,ty,tz', comments='')
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(free[:, 0] - free[0, 0], (free[:, 1] - initial[0]) * 1000)
        ax.axhline(1, color='gray', linestyle='--', label='1 mm target')
        ax.set(xlabel='Simulation time (s)', ylabel='TCP X displacement (mm)')
        ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
        fig.savefig(run / 'free_step.png', dpi=150); plt.close(fig)
        check('free_space_step', {'target_m': .001, 'final_displacement_m': float(free[-1, 1] - initial[0])})
        curves = {}
        trace_refs, trace_forces, trace_actions, trace_times = [], [], [], []
        with imageio.get_writer(run / 'contact.mp4', fps=20, codec='libx264', quality=7) as writer:
            for name, offset in [('aligned', 0.), ('wall', .014), ('sidewall', 0.)]:
                _, info = env.reset(seed=0, options={'tip_offset': [offset, 0, 0]})
                records = [row(info)]
                target = np.array(env.config['hole_center']) + [offset, 0, .005]
                for step in range(195):
                    if name == "sidewall" and step >= 145:
                        target[0] = env.config["hole_center"][0] + .010
                    action = target_action(target, .3 if name == "sidewall" else .2)
                    _, _, terminated, truncated, info = env.step(action)
                    records.append(row(info))
                    trace_times.append(env.reference_times.copy())
                    trace_refs.append(env.reference_trace.copy())
                    trace_forces.append(env.force_trace.copy())
                    trace_actions.append(np.r_[env.reference_times[0], env.accepted_target, info['executed_action']])
                    if step % 2 == 0:
                        frame = np.concatenate([env.render_camera(k) for k in env.config['camera_keys']], axis=1)
                        writer.append_data(frame)
                    assert not terminated, (name, info)
                    assert not truncated
                curves[name] = np.array(records)
                Image.fromarray(env.render_camera('wrist_1')).save(run / f'{name}_close.png')
                if name == 'aligned':
                    assert info['tip_position'][2] < env.config['hole_center'][2] - .012, info
                elif name == 'wall':
                    assert records[-1][3] >= env.config['hole_center'][2] - .0005, info
                    assert info['peak_force'] > .5, info
                    assert max(x[6] for x in records) > 0., 'Wall reaction must oppose downward motion'
                    # Repeated commands do not accumulate references through the wall.
                    assert env.accepted_target[2] > env.config['hole_center'][2] + .018
                else:
                    assert abs(info['tip_position'][0] - .5) < .0012, info
                    assert info['tip_position'][2] < .188, info
                    assert min(x[4] for x in records) < -.1
                    assert info['peak_force'] > .5
                check(name + '_contact', {'final_tip': info['tip_position'].tolist(),
                                         'peak_force_N': info['peak_force']})
        np.savez_compressed(run / 'controller_traces.npz', references=np.concatenate(trace_refs),
                            reference_times=np.concatenate(trace_times),
                            wrenches=np.concatenate(trace_forces), accepted_actions=np.asarray(trace_actions))
        for name, data in curves.items():
            np.savetxt(run / f'{name}.csv', data, delimiter=',',
                       header='time,tip_x,tip_y,tip_z,force_x,force_y,force_z,torque_x,torque_y,torque_z,peak_force', comments='')
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        for name, data in curves.items():
            axes[0].plot(data[:, 0] - data[0, 0], 1000 * (env.config['hole_center'][2] - data[:, 3]), label=name)
            axes[1].plot(data[:, 0] - data[0, 0], np.linalg.norm(data[:, 4:7], axis=1), label=name)
        axes[0].set_ylabel('Tip depth below rim (mm)'); axes[1].set_ylabel('Tool contact force (N)')
        axes[1].set_xlabel('Simulation time (s)')
        for ax in axes: ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(run / 'contact_response.png', dpi=150); plt.close(fig)
        # Full visual observation path over 1000 policy steps / 50,000 physics steps.
        rng = np.random.default_rng(42)
        stability_start = time.monotonic()
        env.reset(seed=42)
        count = 0
        for index in range(args.steps):
            obs, _, terminated, truncated, info = env.step(rng.uniform(-.1, .1, 6))
            assert all(np.isfinite(value).all() for value in obs.values())
            assert not terminated, info
            count += info['substeps']
            if truncated and index + 1 < args.steps:
                env.reset(seed=42 + index)
        assert count == args.steps * 50
        check('stability', {'policy_steps': args.steps, 'physics_steps': count,
                            'seconds': time.monotonic() - stability_start, 'rng_seed': 42})
        env.close()
        assert env._closed and not env._renderers and env._viewer is None
        env = None
        for _ in range(3):
            reopened = FR3PhysicsEnv(render_backend=args.render_backend)
            try: reopened.reset(seed=0)
            finally: reopened.close()
            assert not reopened._renderers
        check('render_context_reopen', {'cycles': 3, 'all_closed': True})
        report['status'] = 'passed'
    except Exception:
        report['traceback'] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if env is not None: env.close()
        report['seconds'] = time.monotonic() - start
        report['finished_utc'] = datetime.now(timezone.utc).isoformat()
        report['artifact_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                     for p in run.iterdir() if p.is_file() and p.name != 'report.json'}
        (run / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

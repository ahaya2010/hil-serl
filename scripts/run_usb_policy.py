#!/usr/bin/env python3
"""Run a USB BC checkpoint on default cameras, optionally retract and show a window."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--episodes', type=int, default=3)
    parser.add_argument('--seed-base', type=int, default=220000000)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--autoplay', action='store_true')
    parser.add_argument('--keep-open', action='store_true')
    parser.add_argument('--withdraw', action='store_true')
    parser.add_argument('--blackout-images', action='store_true', help='Diagnostic visual ablation')
    args = parser.parse_args()
    if args.episodes < 1 or args.seed_base < 0 or (args.headless and args.keep_open):
        parser.error('Invalid episode count, seed, or headless keep-open combination')
    os.environ['MUJOCO_GL'] = 'egl' if args.headless else 'glfw'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
    configure_tensorflow_cpu()
    from serl_launcher.utils.launcher import make_bc_agent
    from serl_launcher.utils.offline_training import restore_snapshot, write_json, sha256
    from nubelax_sim.usb_task import USBInsertionEnv
    from nubelax_sim.intervention import KeyboardIntervention
    from nubelax_sim.usb_viewer import USBPolicyWindow
    from nubelax.policy_schema import ACTION_SCALE
    import cv2
    import imageio.v2 as imageio
    from scipy.spatial.transform import Rotation

    metadata = json.loads((args.checkpoint / 'metadata.json').read_text())
    config = metadata['config']
    if config['kind'] != 'bc' or config['exp_name'] != 'usb_sim':
        raise ValueError('A USB-specific BC checkpoint is required')
    dataset = Path(config['train']['path']).parent
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if sha256(dataset / 'manifest.json') != config['train']['dataset_manifest_sha256']:
        raise ValueError('Training dataset manifest changed')
    seeds = list(range(args.seed_base, args.seed_base + args.episodes))
    if set(seeds) & {r['seed'] for r in manifest['episodes']}:
        raise ValueError('Evaluation seeds overlap collected episodes')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    env = USBInsertionEnv(render_backend=os.environ['MUJOCO_GL'])
    window = video = None
    controls = KeyboardIntervention(args.run_dir / 'window-events.jsonl')
    report = dict(status='running', task=env.config['version'], config_sha256=env.config_sha256,
                  checkpoint=str(args.checkpoint.resolve()), checkpoint_sha256=sha256(args.checkpoint / 'state.msgpack'),
                  control='BC inference from default RGB images and measured robot state',
                  withdrawal='measured-pose feedback after successful insertion' if args.withdraw else None,
                  blackout_images=args.blackout_images, episodes=[],
                  oracle_usage='physical reward, termination and report only; no expert fallback')
    started = time.monotonic()
    try:
        if manifest['config_sha256'] != env.config_sha256:
            raise ValueError('USB task config differs from training data')
        obs, _ = env.reset(seed=seeds[0])
        agent = make_bc_agent(config['seed'], obs, np.zeros(6, np.float32),
                              image_keys=config['image_keys'], encoder_type=config['encoder_type'],
                              proprioception=config.get('proprioception'), loss=config.get('bc_loss', 'nll'),
                              dropout_rate=config.get('dropout_rate', .25),
                              learning_rate=config.get('learning_rate', 3e-4), decay_steps=config.get('decay_steps', 0),
                              image_augmentation=config.get('image_augmentation', True))
        state, _ = restore_snapshot(args.checkpoint, agent.state)
        agent = agent.replace(state=state)
        agent.sample_actions(obs, argmax=True).block_until_ready()
        if not args.headless:
            window = USBPolicyWindow(env.physics, controls, title='FR3 | Learned USB insertion | default cameras',
                                     video_path=args.run_dir / 'usb-policy.mp4')
        else:
            video = imageio.get_writer(args.run_dir / 'usb-policy.mp4', fps=20, codec='libx264', quality=8)
        controls.paused = not ((args.autoplay or args.headless) and controls.focused)

        def draw(observation, status, record=True):
            if window:
                window.draw_observations(observation, status, record=record)
            elif record and video:
                pixels = np.concatenate([observation[k][0] for k in config['image_keys']], axis=1)
                pixels = cv2.resize(pixels, (768, 384), interpolation=cv2.INTER_NEAREST)
                canvas = np.zeros((448, 768, 3), np.uint8)
                canvas[64:] = pixels
                cv2.putText(canvas, status, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 240, 255), 1)
                cv2.putText(canvas, 'wrist_1                              wrist_2 | exact policy RGB',
                            (12, 50), cv2.FONT_HERSHEY_SIMPLEX, .5, (140, 180, 210), 1)
                video.append_data(canvas)

        def wait_for_motion(observation, status):
            if not window:
                return True
            while True:
                window.poll()
                if controls.quit:
                    return False
                if not controls.paused:
                    return True
                draw(observation, status, record=False)
                time.sleep(.05)

        status = 'Ready | Space starts learned insertion'
        with (args.run_dir / 'trajectory.jsonl').open('w') as trace:
            for episode, seed in enumerate(seeds):
                obs, reset_info = env.reset(seed=seed)
                row = dict(seed=seed, randomization=reset_info['randomization'], succeed=False)
                for step in range(env.config['max_episode_steps']):
                    if not wait_for_motion(obs, status):
                        break
                    tick = time.monotonic()
                    policy_obs = {k: (np.zeros_like(v) if args.blackout_images and k in config['image_keys'] else v)
                                  for k, v in obs.items()}
                    action = np.asarray(agent.sample_actions(policy_obs, argmax=True))
                    if not np.isfinite(action).all():
                        raise FloatingPointError('Nonfinite learned action')
                    input_digest = hashlib.sha256(b''.join(policy_obs[k].tobytes() for k in sorted(policy_obs))).hexdigest()
                    next_obs, reward, terminated, truncated, info = env.step(action)
                    trace.write(json.dumps(dict(episode=episode, seed=seed, step=step, source='bc',
                        input_sha256=input_digest, proposed_action=action.tolist(),
                        executed_action=info['executed_action'].tolist(), reason=info['termination_reason'],
                        geometry=info['geometry'], simulation_time=info['simulation_time'])) + '\n')
                    status = (f'Episode {episode+1}/{args.episodes} | BC INSERT | '
                              f'depth {info["geometry"]["depth_m"]*1000:.1f} mm | {info["termination_reason"]}')
                    # These are the images that produced this action, not an extra camera.
                    draw(policy_obs, status, record=episode < 3)
                    obs = next_obs
                    if window:
                        time.sleep(max(0, .05 - (time.monotonic() - tick)))
                    if terminated or truncated:
                        row.update(succeed=info['succeed'], steps=step+1, reason=info['termination_reason'],
                                   geometry=info['geometry'], peak_force_N=info['peak_force'])
                        if window and episode == 0:
                            window.draw_observations(policy_obs, status, snapshot_path=args.run_dir / 'preview.png')
                        break
                if controls.quit:
                    break
                if row['succeed'] and args.withdraw:
                    env.begin_withdrawal()
                    row.update(withdrawn=False, withdrawal_reason='step_budget')
                    target = obs['state'][0, :3].astype(float).copy() + [0, 0, .035]
                    reference = Rotation.from_euler('xyz', obs['state'][0, 3:6]).as_matrix()
                    held = 0
                    for retract_step in range(220):
                        if not wait_for_motion(obs, status):
                            break
                        tick = time.monotonic()
                        current = obs['state'][0]
                        rotation = Rotation.from_euler('xyz', current[3:6]).as_matrix()
                        action = np.r_[np.clip((target-current[:3])/ACTION_SCALE[:3], -.3, .3),
                                       np.clip(Rotation.from_matrix(reference @ rotation.T).as_rotvec()/ACTION_SCALE[3:], -.15, .15)]
                        obs, _, terminated, truncated, info = env.physics.step(action)
                        held = held + 1 if np.linalg.norm(target-obs['state'][0, :3]) < .00025 else 0
                        trace.write(json.dumps(dict(episode=episode, source='withdrawal_feedback',
                            executed_action=info['executed_action'].tolist(), simulation_time=info['simulation_time']))+'\n')
                        status = f'Episode {episode+1}/{args.episodes} | INSERT SUCCESS | WITHDRAW'
                        draw(obs, status, record=episode < 3)
                        if window:
                            time.sleep(max(0, .05-(time.monotonic()-tick)))
                        if terminated or truncated or held >= 10:
                            row.update(withdrawn=held >= 10, withdrawal_reason=info['termination_reason'],
                                       withdrawal_clearance_m=-env.geometry()['depth_m'],
                                       peak_force_with_withdrawal_N=info['peak_force'])
                            break
                report['episodes'].append(row)
                write_json(args.run_dir / 'progress.json', report)
                print(json.dumps(row), flush=True)
                if controls.quit:
                    break
        passed = sum(r['succeed'] for r in report['episodes'])
        complete = len(report['episodes']) == args.episodes
        report.update(successes=passed, requested_episodes=args.episodes, success_rate=passed/args.episodes,
                      status='passed' if complete and passed == args.episodes else 'interrupted' if controls.quit else 'failed',
                      seconds=time.monotonic()-started)
        if args.withdraw and complete and any(not r.get('withdrawn', False) for r in report['episodes']):
            report['status'] = 'failed'
        write_json(args.run_dir / 'report.json', report)
        print(f'USB evaluation: {passed}/{args.episodes}, {report["status"]}', flush=True)
        if args.keep_open and window and not controls.quit:
            if window.writer:
                window.writer.release()
                window.writer = None
            window.finished = True
            controls.paused = True
            while not controls.quit:
                window.poll()
                draw(obs, f'Finished | successful insertions {passed}/{args.episodes} | Esc closes', record=False)
                time.sleep(.05)
    except Exception as error:
        report.update(status='failed', error=repr(error))
        write_json(args.run_dir / 'report.json', report)
        raise
    finally:
        if window:
            window.close()
        if video:
            video.close()
        env.close()
    return 0 if report['status'] in ('passed', 'interrupted') else 1


if __name__ == '__main__':
    raise SystemExit(main())

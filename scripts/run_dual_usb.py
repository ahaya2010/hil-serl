#!/usr/bin/env python3
"""Run continuous A/B USB cycles with separate trained insertion policies."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-a', type=Path)
    parser.add_argument('--checkpoint-b', type=Path)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=20)
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--no-video', action='store_true')
    parser.add_argument('--expert', action='store_true', help='Physics preflight only, explicitly scripted')
    parser.add_argument('--autoplay', action='store_true')
    parser.add_argument('--background', action='store_true', help='Continue automatic simulation when the window loses focus')
    parser.add_argument('--keep-open', action='store_true')
    parser.add_argument('--speed', type=float, default=1., help='Window playback speed; physics timestep stays 1 ms')
    args = parser.parse_args()
    if args.cycles < 1 or not 0 < args.speed <= 10 or (args.headless and args.keep_open):
        parser.error('Invalid cycles, speed, or headless keep-open option')
    if not args.expert and (not args.checkpoint_a or not args.checkpoint_b):
        parser.error('Both station checkpoints are required for learned insertion')
    os.environ['MUJOCO_GL'] = 'egl' if args.headless else 'glfw'
    os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
    from nubelax_sim.dual_usb import DualUSBEnv
    from nubelax_sim.dual_sequence import DualUSBSequence
    from nubelax_sim.intervention import KeyboardIntervention
    from nubelax_sim.usb_viewer import DualUSBWindow
    if not args.expert:
        from serl_launcher.utils.tensorflow_utils import configure_tensorflow_cpu
        configure_tensorflow_cpu()
        from serl_launcher.utils.launcher import make_bc_agent
        from serl_launcher.utils.offline_training import restore_snapshot, sha256
    import cv2
    import imageio.v2 as imageio

    args.run_dir.mkdir(parents=True, exist_ok=False)
    env = DualUSBEnv(render_backend=os.environ['MUJOCO_GL'])
    window = video = sequence = None
    controls = KeyboardIntervention(args.run_dir/'events.jsonl')
    started = time.monotonic()
    report = dict(status='running', requested_rounds=args.cycles, requested_insertions=2*args.cycles,
                  controller='expert physics preflight' if args.expert else 'two station-specific BC policies',
                  transfer_and_withdrawal='measured-pose feedback, known workcell staging poses',
                  scene_randomization='fixed nominal sockets; continuous demonstration, not independent trials',
                  inference_inputs=['wrist_1 RGB 128x128', 'wrist_2 RGB 128x128', 'robot state 19'],
                  oracle_usage='success and faults only during learned insertion; no expert fallback',
                  order=['A_insert', 'A_withdraw', 'B_insert', 'B_withdraw', 'return_to_A'],
                  config_sha256=env.config_sha256, task=env.config['version'], checkpoints={})

    def save():
        temporary = args.run_dir/'report.tmp.json'
        temporary.write_text(json.dumps(report, indent=2)+'\n')
        temporary.replace(args.run_dir/'report.json')

    try:
        if args.expert and args.headless and args.no_video:
            env.physics.render_images = False
        obs, _ = env.reset(seed=350000000, options={'fixed_scene': True, 'tip_offset': [0, 0, 0],
                                                    'orientation_offset': [0, 0, 0]})
        agents = {}
        if not args.expert:
            for port, path in [('A', args.checkpoint_a), ('B', args.checkpoint_b)]:
                metadata = json.loads((path/'metadata.json').read_text())
                c = metadata['config']
                if c['kind'] != 'bc' or c['exp_name'] != 'usb_dual_' + port.lower():
                    raise ValueError(f'{port} requires its matching dual-scene checkpoint')
                manifest_path = Path(c['train']['path']).parent/'manifest.json'
                manifest = json.loads(manifest_path.read_text())
                if (sha256(manifest_path) != c['train']['dataset_manifest_sha256'] or
                        manifest['config_sha256'] != env.config_sha256 or manifest['target_port'] != port):
                    raise ValueError('Checkpoint task/data provenance mismatch')
                agent = make_bc_agent(c['seed'], obs, np.zeros(6, np.float32),
                    image_keys=c['image_keys'], encoder_type=c['encoder_type'], proprioception=c.get('proprioception'),
                    loss=c.get('bc_loss', 'nll'), dropout_rate=c.get('dropout_rate', .25),
                    learning_rate=c.get('learning_rate', 3e-4), decay_steps=c.get('decay_steps', 0),
                    image_augmentation=c.get('image_augmentation', True))
                state, _ = restore_snapshot(path, agent.state)
                agents[port] = agent.replace(state=state)
                agents[port].sample_actions(obs, argmax=True).block_until_ready()
                report['checkpoints'][port] = dict(path=str(path.resolve()), sha256=sha256(path/'state.msgpack'))
        if not args.headless:
            window = DualUSBWindow(env.physics, controls, title=f'FR3 USB | A vertical / B horizontal | {args.cycles} rounds',
                                   video_path=None if args.no_video else args.run_dir/'dual-usb.mp4')
            window.controller_label = 'EXPERT PREFLIGHT' if args.expert else 'BC INSERTION'
            window.rounds = args.cycles
            window.background_playback = args.background
            if args.background:
                def focus_callback(handle, focused):
                    controls.focused = bool(focused)
                    controls.clear('playback_focus_change')
                    controls.log('playback_focus', focused=bool(focused), paused=controls.paused)
                window.glfw.set_window_focus_callback(window.window, focus_callback)
        elif not args.no_video:
            video = imageio.get_writer(args.run_dir/'dual-usb.mp4', fps=20, codec='libx264', quality=8)
        controls.paused = not (args.headless or (args.autoplay and (controls.focused or args.background)))
        tick = [time.monotonic()]
        progress_round = [0]
        snapshots = set()

        def status(s):
            counts = {p: sum(r['station'] == p for r in s.completed) for p in ('A', 'B')}
            return f'Round {s.round}/{args.cycles} | A {counts["A"]} / B {counts["B"]} | {s.phase}'

        def before_step(s):
            while window:
                window.poll()
                if controls.quit or (args.run_dir/'STOP').exists():
                    raise InterruptedError('Operator stopped playback')
                if not controls.paused:
                    break
                window.draw_observations(s.obs, status(s))
                time.sleep(.05)
            if (args.run_dir/'STOP').exists():
                raise InterruptedError('STOP file requested')
            tick[0] = time.monotonic()

        with (args.run_dir/'trajectory.jsonl').open('w') as trace:
            def after_step(s, row, input_obs):
                trace.write(json.dumps(row)+'\n')
                label = status(s)
                if row['reason'] == 'success':
                    label += ' | INSERT OK'
                if window:
                    snapshot = None
                    if row['reason'] == 'success' and row['station'] not in snapshots:
                        snapshots.add(row['station'])
                        snapshot = args.run_dir/f'preview-{row["station"].lower()}.png'
                    window.draw_observations(input_obs, label, record=not args.no_video, snapshot_path=snapshot)
                    time.sleep(max(0, .05/args.speed-(time.monotonic()-tick[0])))
                elif video:
                    frame = np.concatenate([input_obs[k][0] for k in ('wrist_1', 'wrist_2')], axis=1)
                    frame = cv2.resize(frame, (768, 384), interpolation=cv2.INTER_NEAREST)
                    cv2.putText(frame, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
                    video.append_data(frame)
                if s.completed_rounds > progress_round[0]:
                    progress_round[0] = s.completed_rounds
                    print(f'Completed A/B round {s.completed_rounds}/{args.cycles}', flush=True)
                    report.update(completed_rounds=s.completed_rounds, insertions=s.completed, steps=s.steps)
                    save()

            def action_fn(port, observation, task):
                if args.expert:
                    g = task.geometry()
                    return task.expert_action(.01 if g['lateral_m'] > .00012 or g['tilt_rad'] > .004 else -.009), 'expert_preflight'
                return np.asarray(agents[port].sample_actions(observation, argmax=True)), 'bc'

            sequence = DualUSBSequence(env, action_fn, before_step, after_step)
            sequence.run(args.cycles)
        assert sequence.completed_rounds == args.cycles and len(sequence.completed) == 2*args.cycles
        assert all(r['inserted'] and r['withdrawn'] for r in sequence.completed)
        print(f'Completed A/B round {args.cycles}/{args.cycles}', flush=True)
        report['status'] = 'passed'
    except InterruptedError as error:
        report.update(status='interrupted', error=str(error))
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        if sequence:
            report.update(completed_rounds=sequence.completed_rounds, insertions=sequence.completed, steps=sequence.steps)
        report.update(reset_count=env.reset_count, simulation_time=float(env.physics.data.time),
                      completed_insertions=sum(r['inserted'] for r in report.get('insertions', [])),
                      completed_withdrawals=sum(r['withdrawn'] for r in report.get('insertions', [])),
                      seconds=time.monotonic()-started, peak_force_N=float(env.physics.peak_force))
        if window and window.writer:
            window.writer.release()
            window.writer = None
        if video:
            video.close()
        save()
        print(json.dumps({k: v for k, v in report.items() if k != 'insertions'}), flush=True)
        if window and report['status'] == 'passed':
            window.finished = True
            window.draw_observations(sequence.obs, f'FINISHED | {args.cycles} A/B rounds | {2*args.cycles} insertions',
                                     snapshot_path=args.run_dir/'finished.png')
        try:
            if window and args.keep_open and not controls.quit and report['status'] == 'passed':
                window.finished = True
                while not controls.quit:
                    window.poll()
                    window.draw_observations(sequence.obs, f'FINISHED | {args.cycles} A/B rounds | {2*args.cycles} insertions | Esc closes')
                    time.sleep(.05)
        finally:
            if window:
                window.close()
            env.close()
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

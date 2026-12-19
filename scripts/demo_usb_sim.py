#!/usr/bin/env python3
"""Torque-driven FR3 USB-shaped plug insertion/withdrawal demo, scripted control."""

import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--cycles', type=int, default=3, help='0 repeats until Esc/window close')
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--config', type=Path, default=ROOT/'configs/sim_usb_demo.json')
    args = parser.parse_args()
    if args.cycles < 0 or (args.headless and args.cycles == 0):
        parser.error('Headless demo needs a finite positive cycle count')
    args.run_dir.mkdir(parents=True, exist_ok=False)
    os.environ['MUJOCO_GL'] = 'egl' if args.headless else 'glfw'
    from nubelax_sim.env import FR3PhysicsEnv
    from nubelax_sim.intervention import KeyboardIntervention, InterventionWindow
    from nubelax.policy_schema import ACTION_SCALE, fixture_transform, transform_point
    import cv2
    env = FR3PhysicsEnv(args.config, render_backend=os.environ['MUJOCO_GL'], render_images=False)
    controls = KeyboardIntervention(args.run_dir/'events.jsonl')
    window = writer = None
    report = dict(status='running', controller='scripted geometric waypoints, no learned policy',
                  task='simplified USB-A mechanical insertion and withdrawal', cycles=[], peak_force_N=0.)
    (args.run_dir/'config.json').write_text(args.config.read_text())
    frames = 0
    try:
        env.reset(seed=24, options={'tip_offset': [.015, 0, .015]})
        if not args.headless:
            window = InterventionWindow(env, controls, title='MuJoCo FR3 | USB insertion + withdrawal | SCRIPTED DEMO',
                                        video_path=args.run_dir/'usb-demo.mp4')
        else:
            writer = cv2.VideoWriter(str(args.run_dir/'usb-demo.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 20, (640, 480))
            if not writer.isOpened():
                raise RuntimeError('Video encoder unavailable')
        controls.paused = False
        frame = fixture_transform(env.config)
        rotation = frame[:3, :3] @ Rotation.from_euler('x', np.pi).as_matrix()
        length = env.config['peg_length']
        cycle = 0
        # Tip coordinates relative to socket; every move uses the same 20 Hz
        # bounded action and 1 kHz impedance/physics path as the training task.
        phases = [('ALIGN', [0, 0, .035], 8), ('APPROACH', [0, 0, .006], 8),
                  ('INSERT', [0, 0, -.009], 25), ('WITHDRAW', [0, 0, .035], 15),
                  ('CLEAR', [.015, 0, .035], 15)]
        while not controls.quit and (args.cycles == 0 or cycle < args.cycles):
            result = dict(cycle=cycle+1, inserted=False, withdrawn=False)
            for phase, tip, hold in phases:
                target = transform_point(np.asarray(tip)+[0, 0, length], frame)
                held = 0
                phase_steps = 0
                while held < hold and not controls.quit:
                    tick = time.monotonic()
                    if window:
                        window.poll()
                        if controls.quit:
                            break
                        if controls.paused:
                            window.draw('USB DEMO paused | Space resumes scripted motion')
                            time.sleep(.05)
                            continue
                    pos, rot = env.controller.pose()
                    error = Rotation.from_matrix(rotation @ rot.T).as_rotvec()
                    action = np.r_[np.clip((target-pos)/ACTION_SCALE[:3], -.22, .22),
                                   np.clip(error/ACTION_SCALE[3:], -.15, .15)]
                    _, _, terminated, truncated, info = env.step(action)
                    report['peak_force_N'] = max(report['peak_force_N'], info['peak_force'])
                    if terminated or truncated:
                        raise RuntimeError(f'USB motion stopped: {info["termination_reason"]}')
                    actual = transform_point(env.data.site_xpos[env.tip_id], frame, inverse=True)
                    aligned = np.linalg.norm(actual-np.asarray(tip)) < .00025
                    held = held+1 if aligned else 0
                    if phase == 'INSERT' and held >= hold:
                        result.update(inserted=True, insertion_depth_m=float(-actual[2]))
                    if phase == 'WITHDRAW' and held >= hold:
                        result.update(withdrawn=True, withdrawal_clearance_m=float(actual[2]))
                    status = f'USB-A SIMPLIFIED | SCRIPTED | cycle {cycle+1} | {phase} | depth {-actual[2]*1000:.1f} mm'
                    if window:
                        # Record the first three cycles; an open-ended presentation
                        # must not create an unbounded video file.
                        window.draw(status, record=cycle < 3, mode='SCRIPTED USB DEMO',
                                    instructions='Space pause/resume | Esc exit | focus loss pauses\nSimplified mechanical connector; geometric controller')
                    else:
                        image = env.render_camera()
                        cv2.putText(image, f'USB scripted | {phase}', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .7, (240, 240, 240), 2)
                        writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                    with (args.run_dir/'trajectory.jsonl').open('a') as stream:
                        stream.write(json.dumps(dict(frame=frames, cycle=cycle+1, phase=phase,
                            simulation_time=env.data.time, tip=actual.tolist(), action=info['executed_action'].tolist(),
                            contacts=int(env.data.ncon), peak_force_N=info['peak_force']))+'\n')
                    frames += 1
                    phase_steps += 1
                    if phase_steps > 400:
                        raise RuntimeError(f'Waypoint failed to settle: {phase}')
                    if window:
                        time.sleep(max(0, .05-(time.monotonic()-tick)))
                if controls.quit:
                    break
            if controls.quit:
                break
            assert result['inserted'] and result['withdrawn']
            report['cycles'].append(result)
            cycle += 1
            # Start a fresh episode budget after a full physical withdrawal.
            # No reset/qpos change between cycles.
            env.steps = 0
            (args.run_dir/'progress.json').write_text(json.dumps(report, indent=2)+'\n')
            print(json.dumps(result), flush=True)
        report['status'] = 'passed' if report['cycles'] else 'stopped_before_complete_cycle'
    except Exception as error:
        report.update(status='failed', error=repr(error))
        raise
    finally:
        if window:
            window.close()
        if writer:
            writer.release()
        env.close()
        report.update(frames=frames, resources_closed=True)
        (args.run_dir/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()

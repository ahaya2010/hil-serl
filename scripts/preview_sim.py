#!/usr/bin/env python3
"""Windowed FR3 preview; discrete key commands, not the later P6 HIL collector."""

import argparse
from collections import deque
import json
import os
from pathlib import Path
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['p1', 'p2'], default='p1')
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error('--seconds must be positive')
    if args.report and args.report.exists():
        parser.error('Report already exists')
    os.environ['MUJOCO_GL'] = 'glfw'
    from nubelax_sim.env import FR3PhysicsEnv
    commands = deque(maxlen=1)
    stop = False
    # One key event = one small policy step. No held-key state or replay routing.
    mapping = {'W': (0, 1), 'S': (0, -1), 'A': (1, 1), 'D': (1, -1),
               'Q': (2, 1), 'E': (2, -1), 'I': (3, 1), 'K': (3, -1),
               'J': (4, 1), 'L': (4, -1), 'U': (5, 1), 'O': (5, -1)}

    def key(code):
        nonlocal stop
        if code == 256:
            stop = True
        elif 0 <= code < 256 and chr(code).upper() in mapping:
            axis, sign = mapping[chr(code).upper()]
            action = np.zeros(6); action[axis] = sign * .2
            commands.append(action)

    if args.phase == 'p2':
        from nubelax_sim.insertion_env import NubelaXSimEnv
        env = NubelaXSimEnv(render_mode='human', render_backend='glfw')
        physics = env.physics
    else:
        env = FR3PhysicsEnv(render_mode='human', render_backend='glfw', render_images=False)
        physics = env
    physics.viewer_key_callback = key
    report = {'phase': args.phase + ' preview', 'status': 'failed', 'steps': 0, 'key_events_executed': 0}
    start = time.monotonic()
    try:
        env.reset(seed=0)
        report['window_opened'] = bool(physics._viewer.is_running())
        assert report['window_opened']
        print('W/S X, A/D Y, Q/E Z; I/K roll, J/L pitch, U/O yaw; Esc exit.', flush=True)
        while time.monotonic() - start < args.seconds and physics._viewer.is_running() and not stop:
            tick = time.monotonic()
            action = commands.popleft() if commands else np.zeros(6)
            report['key_events_executed'] += int(np.any(action))
            _, _, terminated, truncated, info = env.step(action)
            report['steps'] += 1
            if terminated or truncated:
                report['stop_reason'] = info['termination_reason']
                break
            time.sleep(max(0, .05 - (time.monotonic() - tick)))
        report['status'] = 'passed'
    finally:
        env.close()
        report['resources_closed'] = env._closed and physics._viewer is None
        report['seconds'] = time.monotonic() - start
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()

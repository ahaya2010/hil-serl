#!/usr/bin/env python3
"""Reintegrate committed executed actions, verify states, export annotated video."""

import argparse
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MUJOCO_GL', 'egl')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

import cv2
import imageio.v2 as imageio
import numpy as np
from fetch_luoshi_assets import verify_assets
from luoshi_sim.data import load_episodes, SOURCES
from luoshi_sim.env import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', required=True, type=Path)
    parser.add_argument('--episode', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    verify_assets()
    matches = [(entry, arrays) for entry, arrays in load_episodes(args.replay)
               if entry['episode_id'] == args.episode]
    if len(matches) != 1:
        raise ValueError('Expected one committed episode')
    entry, arrays = matches[0]
    summary = entry['summary']
    env = make_env(summary.get('task', 'dual_preheld'), images=False, max_steps=len(arrays['actions']))
    obs, _ = env.reset(seed=summary['seed'], options={'spread': summary['spread']})
    names = {v: k for k, v in SOURCES.items()}
    def frame_for(source, step):
        frame = np.concatenate([env.render('overview', 640, 480), env.render('closeup', 640, 480)], axis=1)
        if env.task_name == 'left_cycle':
            bottom = np.full((240, 1280, 3), 22, np.uint8)
            bottom[:, :320] = env.render('left_wrist', 320, 240)
            bottom[30:210, 640:960] = env.render('scene', 320, 180)
            frame = np.concatenate([frame, bottom])
            status = env.info()
            lines = [f"Phase: {status['phase']}", f"Inserted: {status['inserted']}",
                     f"Withdrawn: {status['withdrawn']}",
                     f"Return: {status['return_position_error_m']*1000:.2f} mm",
                     f"Rotation: {status['return_rotation_error_rad']:.4f} rad"]
            for i, text in enumerate(lines):
                cv2.putText(frame, text, (335, 520+34*i), cv2.FONT_HERSHEY_SIMPLEX, .55, (230, 230, 230), 1)
            cv2.putText(frame, 'D405 (sim)', (12, 704), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 210, 50), 2)
            cv2.putText(frame, 'ZED Mini (sim)', (660, 704), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 210, 50), 2)
        cv2.putText(frame, f'AR5 MuJoCo | {args.episode} | step {step} | {source}',
                    (15, 27), cv2.FONT_HERSHEY_SIMPLEX, .65, (255, 195, 45), 2)
        return frame
    error = 0.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    try:
        with imageio.get_writer(args.output, fps=20, codec='libx264', quality=8) as writer:
            for step, action in enumerate(arrays['actions']):
                np.testing.assert_allclose(obs['state'], arrays['obs_state'][step], atol=1e-6, rtol=1e-6)
                source = names[int(arrays['sources'][step])]
                frame = frame_for(source, step)
                cv2.putText(frame, 'AR5 candidate / official AG95 CAD / D405 + ZED Mini / physics replay',
                            (15, 54), cv2.FONT_HERSHEY_SIMPLEX, .55, (220, 220, 220), 1)
                writer.append_data(frame)
                obs, reward, term, trunc, info = env.step(action)
                error = max(error, float(np.max(np.abs(obs['state'] - arrays['obs_state'][step + 1]))))
                np.testing.assert_allclose(reward, arrays['rewards'][step], atol=1e-6)
                assert term == arrays['terminated'][step] and trunc == arrays['truncated'][step]
                if term or trunc:
                    assert step == len(arrays['actions']) - 1
            assert error < 1e-6
            frame = frame_for('FINAL FRAME (1s freeze)', len(arrays['actions']))
            cv2.putText(frame, f"FULL TASK SUCCESS={info['success']}",
                        (15, 82), cv2.FONT_HERSHEY_SIMPLEX, .7, (60, 225, 130), 2)
            imageio.imwrite(args.output.with_suffix('.png'), frame)
            for _ in range(20):
                writer.append_data(frame)
        result = dict(status='passed', episode=args.episode, seed=summary['seed'],
                      max_state_error=error, success=info['success'], frames=len(arrays['actions'])+20,
                      episode_sha256=entry['episode']['sha256'], human_participated=summary['human_participated'])
        args.output.with_suffix('.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result, indent=2))
    finally:
        env.close()


if __name__ == '__main__':
    main()

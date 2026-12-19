#!/usr/bin/env python3
"""Record calibrated-fixture approach followed by an unassisted learned policy."""
import argparse
import json
from pathlib import Path
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from luoshi_mujoco import configure_jax, load_policy, policy_action, simulation
from luoshi_sim.approach import FixtureApproach, handoff_measurements, initialize_ready
from luoshi_sim.data import atomic_json, digest, save_npz
from luoshi_sim.env import identity


def frame(env, observation, phase, checkpoint, info):
    upper = np.concatenate([env.render('overview', 640, 480), env.render('closeup', 640, 480)], axis=1)
    lower = np.zeros((320, 1280, 3), np.uint8)
    for column, (key, title) in enumerate((('left_wrist', 'Left D405'), ('right_wrist', 'Right D405'),
                                         ('scene', 'Fixed ZED Mini'))):
        start = column * 426
        lower[:, start:start + 426] = cv2.resize(observation[key][0], (426, 320))
        cv2.rectangle(lower, (start, 0), (start + 426, 30), (15, 15, 15), -1)
        cv2.putText(lower, title + ' | policy RGB', (start + 8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    .5, (245, 245, 245), 1)
    picture = np.vstack([upper, lower])
    cv2.rectangle(picture, (0, 0), (1280, 92), (15, 15, 15), -1)
    g = env.geometry()
    lines = [f'AR5 / AG95 CAD / table top 720 mm | {phase}',
             f'{checkpoint.parent.parent.name}/{checkpoint.name} | simulation {env.data.time:.2f} s',
             f"depth {g['depth_m']*1000:.2f} mm | lateral {g['lateral_m']*1000:.2f} mm | "
             f"peak force {env.episode_contact_max:.2f} N | success {info.get('success', False)}"]
    for row, line in enumerate(lines):
        cv2.putText(picture, line, (12, 24 + row * 29), cv2.FONT_HERSHEY_SIMPLEX,
                    .58, (235, 235, 235), 1, cv2.LINE_AA)
    return picture


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=9000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    args.checkpoint = args.checkpoint.resolve()
    configure_jax()
    env = simulation('table72', max_steps=1000)
    states, actions, rows = [], [], []
    try:
        agent = load_policy(args.checkpoint, env)
        obs = initialize_ready(env, args.seed)
        approach = FixtureApproach()
        states.append(obs['state'])
        initial_qpos, initial_qvel = env.data.qpos.copy(), env.data.qvel.copy()
        phase, gate, info = 'FIXTURE APPROACH', None, env.info()
        count = 0
        with imageio.get_writer(args.output / 'full-rollout.mp4', fps=20, codec='libx264', quality=8) as video:
            picture = frame(env, obs, phase, args.checkpoint, info)
            imageio.imwrite(args.output / 'initial.png', picture)
            video.append_data(picture)
            for _ in range(900):
                elapsed = 0.
                if phase == 'FIXTURE APPROACH':
                    action = approach.action(env)
                    if approach.complete:
                        gate = handoff_measurements(env)
                        assert gate['passed']
                        phase = 'LEARNED POLICY'
                        imageio.imwrite(args.output / 'handoff.png', frame(env, obs, phase, args.checkpoint, info))
                if phase == 'LEARNED POLICY':
                    started = time.monotonic()
                    action = policy_action(agent, obs, env)
                    elapsed = time.monotonic() - started
                next_obs, reward, term, trunc, info = env.step(action)
                actions.append(info['executed_action'])
                states.append(next_obs['state'])
                rows.append(dict(step=env.steps, phase=phase, time=float(env.data.time),
                                 proposed_action=np.asarray(action).tolist(),
                                 executed_action=np.asarray(info['executed_action']).tolist(),
                                 inference_seconds=elapsed, geometry=info['geometry'], reward=reward,
                                 success=info['success'], failure=info['failure']))
                obs = next_obs
                picture = frame(env, obs, phase, args.checkpoint, info)
                video.append_data(picture)
                count += 1
                if term or trunc:
                    break
            imageio.imwrite(args.output / 'final.png', picture)
            frozen = frame(env, obs, 'END FRAME - DISPLAY FREEZE', args.checkpoint, info)
            for _ in range(20):
                video.append_data(frozen)
        assert gate is not None and any(r['phase'] == 'LEARNED POLICY' for r in rows)
        (args.output / 'trajectory.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        save_npz(args.output / 'trajectory.npz', dict(state=np.asarray(states), actions=np.asarray(actions),
                 initial_qpos=initial_qpos, initial_qvel=initial_qvel))
        result = dict(status='completed', success=bool(info['success']), failure=info['failure'],
                      checkpoint=str(args.checkpoint), checkpoint_sha256=digest(args.checkpoint / 'state.msgpack'),
                      identity=identity('table72'), seed=args.seed, handoff=gate,
                      steps=count, physics_seconds=float(env.data.time), video_frames=count+21,
                      approach_steps=sum(r['phase'] == 'FIXTURE APPROACH' for r in rows),
                      policy_steps=sum(r['phase'] == 'LEARNED POLICY' for r in rows),
                      human_participated=False, scripted_takeover=False,
                      approach='known fixed fixture waypoints; not vision estimation',
                      policy='checkpoint actions only after handoff; simulation pauses for inference',
                      final_display_freeze_frames=20)
        atomic_json(args.output / 'report.json', result)
        print(json.dumps(result, indent=2))
        if not info['success']:
            raise RuntimeError('Full approach-policy demonstration failed; records retained')
    finally:
        env.close()


if __name__ == '__main__':
    main()

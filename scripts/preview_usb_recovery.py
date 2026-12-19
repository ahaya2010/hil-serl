#!/usr/bin/env python3
"""Render six recorded camera examples with simulated takeover annotations."""

import argparse
import json
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np

from nubelax_sim.episode_data import load_episode, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.root / 'manifest.json').read_text())
    output = args.root / 'preview.mp4'
    if output.exists():
        raise FileExistsError(output)
    seen, selected, frames = set(), [], 0
    with imageio.get_writer(output, fps=20, codec='libx264', quality=8) as video:
        for row in manifest['episodes']:
            case = (row['port'], row['category'])
            if case in seen:
                continue
            seen.add(case)
            arrays = load_episode(args.root / row['file'])
            selected.append(dict(episode_id=row['episode_id'], start_frame=frames,
                                 frames=row['steps'], port=row['port'], category=row['category']))
            for step in range(row['steps']):
                views = np.concatenate([arrays['obs_' + k][step + 1, 0]
                                        for k in ('wrist_1', 'wrist_2')], axis=1)
                frame = np.zeros((480, 768, 3), np.uint8)
                frame[96:] = cv2.resize(views, (768, 384), interpolation=cv2.INTER_NEAREST)
                active = bool(arrays['has_intervention'][step])
                label = 'SIMULATED TAKEOVER (scripted)' if active else 'SCRIPTED MISALIGNED APPROACH'
                lines = [f"USB {row['port']} | {row['category']} | reset offset {1000 * row['requested_offset_m']:.1f} mm",
                         f"t={arrays['observation_timestamp_ns'][step + 1] / 1e9:.2f}s | step {step} | {arrays['phases'][step]}",
                         label + (' | SUCCESS' if step == row['steps'] - 1 and row['succeed'] else '')]
                for index, text in enumerate(lines):
                    cv2.putText(frame, text, (12, 25 + 29 * index), cv2.FONT_HERSHEY_SIMPLEX,
                                .6, (255, 180, 80) if active else (220, 220, 220), 1, cv2.LINE_AA)
                video.append_data(frame)
                frames += 1
    with imageio.get_reader(output) as reader:
        decoded = sum(1 for _ in reader)
    assert decoded == frames
    write_json(args.root / 'preview.json', dict(status='passed', frames=frames, fps=20,
                                               synthetic=True, episodes=selected))
    print(f'{output}: {frames} verified frames')


if __name__ == '__main__':
    main()

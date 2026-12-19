#!/usr/bin/env python3
"""Export recorded RGB frames from one audited, unassisted successful rollout."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from nubelax_sim.episode_data import load_episode, sha256, write_json


def export(args):
    root = args.evaluation.resolve()
    report = json.loads((root / 'report.json').read_text())
    audit = json.loads((root / 'audit.json').read_text())
    protocol = json.loads((root / 'protocol.json').read_text())
    if report['status'] != 'completed' or audit['status'] != 'passed':
        raise ValueError('Require a completed and audited evaluation')
    if report['protocol_sha256'] != audit['protocol_sha256'] or sha256(root / 'protocol.json') != audit['protocol_sha256']:
        raise ValueError('Evaluation protocol changed')
    matches = [r for r in report['episodes'] if r['policy'] == args.policy and r['seed'] == args.seed]
    if len(matches) != 1 or not matches[0]['succeed']:
        raise ValueError('Select exactly one successful rollout')
    row = matches[0]
    source = root / row['file']
    if sha256(source) != row['sha256']:
        raise ValueError('Recorded trajectory changed')
    arrays = load_episode(source)
    infos = json.loads(str(arrays['infos_json']))
    metadata = json.loads(str(arrays['metadata_json']))
    if arrays['has_intervention'].any() or any(i['intervention_source'] != 'none' for i in infos):
        raise ValueError('This exporter requires an unassisted rollout')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fonts = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    title_font = ImageFont.truetype(fonts, 26)
    text_font = ImageFont.truetype(fonts, 21)
    small_font = ImageFont.truetype(fonts, 17)
    initial_time = int(arrays['observation_timestamp_ns'][0])
    raw_path = output / 'recorded-rgb.mp4'
    labeled_path = output / f'{args.policy}-success-seed{args.seed}.mp4'
    with imageio.get_writer(raw_path, fps=20, codec='libx264', quality=9,
                           pixelformat='yuv420p') as raw_video, \
            imageio.get_writer(labeled_path, fps=20, codec='libx264', quality=9,
                               pixelformat='yuv420p') as labeled_video:
        for i, info in enumerate(infos):
            rgb = np.concatenate([arrays['obs_' + k][i, 0] for k in ('wrist_1', 'wrist_2')], axis=1)
            raw_video.append_data(rgb)
            canvas = Image.new('RGB', (1024, 672), '#101923')
            draw = ImageDraw.Draw(canvas)
            draw.text((18, 10), f'{args.policy.upper()} | USB insertion | seed {args.seed}', font=title_font, fill='white')
            draw.text((18, 46), 'Recorded MuJoCo rollout  |  no interventions  |  20 fps', font=text_font, fill='#9ac2df')
            draw.text((18, 76), 'wrist_1: recorded RGB (128 x 128, enlarged 4x)', font=small_font, fill='#bac8d4')
            draw.text((530, 76), 'wrist_2: recorded RGB (128 x 128, enlarged 4x)', font=small_font, fill='#bac8d4')
            canvas.paste(Image.fromarray(rgb).resize((1024, 512), Image.Resampling.NEAREST), (0, 96))
            g = info['geometry']
            elapsed = (int(arrays['observation_timestamp_ns'][i]) - initial_time) / 1e9
            draw.text((18, 615), f't={elapsed:.3f}s   lateral={g["lateral_m"]*1000:.3f} mm   '
                      f'depth={g["depth_m"]*1000:.3f} mm', font=text_font, fill='white')
            status = 'SUCCESS' if info['succeed'] else 'RUNNING'
            draw.text((18, 645), f'{status}   |   depth > 0: inside socket   |   interventions: 0',
                      font=small_font, fill='#70e6a3' if info['succeed'] else '#bac8d4')
            labeled_video.append_data(np.asarray(canvas))
            if i == len(infos) - 1:
                canvas.save(output / 'final-frame.png')
    video_checks = {}
    for path in (raw_path, labeled_path):
        with imageio.get_reader(path) as reader:
            frames = 0
            video_metadata = reader.get_meta_data()
            for frame in reader:
                frames += 1
                shape = list(frame.shape)
        if frames != len(infos) or video_metadata['fps'] != 20:
            raise AssertionError('Video frame count/rate differs from recorded observations')
        video_checks[path.name] = dict(sha256=sha256(path), frames=frames, fps=20,
                                       shape=shape, playback_seconds=frames / 20)
    result = dict(status='passed', created_utc=datetime.now(timezone.utc).isoformat(),
        source_script_sha256=sha256(__file__), source_trajectory=str(source),
        source_sha256=sha256(source), source_report_sha256=sha256(root / 'report.json'),
        source_audit_sha256=sha256(root / 'audit.json'), policy=protocol['policies'][args.policy],
        seed=args.seed, condition=row['condition'], steps=row['steps'],
        synthetic=True, human_participated=False, interventions=0,
        requested_offset_mm=float(np.linalg.norm(metadata['randomization']['tip_offset'][:2]) * 1000),
        initial_geometry=infos[0]['geometry'], final_geometry=infos[-1]['geometry'],
        simulation_seconds=(int(arrays['observation_timestamp_ns'][-1]) - initial_time) / 1e9,
        final_success_hold_s=infos[-1]['success_hold_s'], peak_force_N=row['peak_force_N'],
        videos=video_checks, note='Existing RGB observations only; no simulator rerun. '
        'Annotated copy enlarges pixels by 4x and adds logged metrics. '
        'Constant 20 fps playback includes reset and final observation frames.')
    write_json(output / 'manifest.json', result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation', type=Path, required=True)
    parser.add_argument('--policy', default='sac')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    export(parser.parse_args())


if __name__ == '__main__':
    main()

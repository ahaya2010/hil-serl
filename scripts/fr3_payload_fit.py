#!/usr/bin/env python3
"""Fit static payload candidates from saved captures; no hardware connections."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))
from tabletop_pick.payload import fit_static_payload, summarize_static


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection', type=Path, required=True,
                        help='collection_progress.json from separately executed static poses')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gravity-base', type=float, nargs=3, required=True,
                        help='Verified gravity acceleration in base XYZ; never assume upright mounting')
    parser.add_argument('--gravity-source', required=True,
                        help='Evidence for the actual mounting/gravity direction')
    args = parser.parse_args()
    captures = [Path(item['static_capture']) for item in json.loads(args.collection.read_text())
                if 'static_capture' in item]
    observations, reference = [], None
    config_keys = ('m_ee_kg', 'm_load_kg', 'F_x_Cee', 'F_x_Cload', 'I_ee', 'I_load', 'F_T_EE', 'EE_T_K')
    report = {'motion_sent': False, 'parameters_written': False, 'captures': list(map(str, captures)),
              'gravity_base_m_s2': args.gravity_base, 'gravity_source': args.gravity_source}
    try:
        for directory in captures:
            meta = json.loads((directory / 'report.json').read_text())
            if not meta['ok'] or not meta['robot']['stationary_reference_qualified']:
                raise ValueError(f'Capture not qualified as stationary: {directory}')
            before = json.loads((directory / 'robot_before.json').read_text())
            after = json.loads((directory / 'robot_after.json').read_text())
            if reference is None:
                reference = before['arm']
            for snapshot in (before, after):
                if not snapshot['gripper']['ok'] or snapshot['gripper']['is_grasped']:
                    raise ValueError('Empty gripper required for added-tool identification')
                if any(not np.allclose(reference[k], snapshot['arm'][k], rtol=0, atol=1e-6)
                       for k in config_keys):
                    raise ValueError('Tool/payload/stiffness configuration changed between samples')
            rows = [json.loads(line) for line in (directory / 'arm_states.jsonl').read_text().splitlines()]
            if any(not np.allclose(row['F_T_EE'], reference['F_T_EE'], rtol=0, atol=1e-6) or
                   not np.allclose(row['EE_T_K'], reference['EE_T_K'], rtol=0, atol=1e-6) for row in rows):
                raise ValueError('Frame changed during recording')
            observation = summarize_static(rows, args.gravity_base)
            observation['source'] = str(directory)
            observations.append(observation)
        report['observations'] = observations
        report['fit'] = fit_static_payload(observations)
        report['ok'] = report['fit']['mass_com_candidate_qualified']
    except (ValueError, KeyError) as error:
        report.update(ok=False, error=str(error), observations=observations)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'report': str(args.output), **report.get('fit', {}),
                      'ok': report['ok'], 'error': report.get('error')}, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

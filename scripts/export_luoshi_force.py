#!/usr/bin/env python3
"""Export aligned force subsets without decoding RGB or changing source data."""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'serl_robot_infra'))
from usb_insertion.recording import read_steps


def export(run, output, arms=('left',)):
    rows = list(read_steps(Path(run)/'episode', array_keys=[]))
    arrays = {}
    for boundary in ('observation', 'next_observation'):
        values = {key: np.full((len(rows), 7*len(arms)), np.nan, np.float64)
                  for key in ('joint_torque_measured', 'external_torque_measured')}
        valid = np.zeros((len(rows), len(arms)), bool)
        stamps = np.zeros((len(rows), len(arms)), np.int64)
        cutoff = np.zeros(len(rows), np.int64)
        pair_valid = np.zeros(len(rows), bool)
        for i, (_, meta) in enumerate(rows):
            aligned = meta.get('force_telemetry', {}).get(boundary, {})
            cutoff[i] = aligned.get('cutoff_monotonic_ns', 0)
            pair_valid[i] = aligned.get('valid', False)
            for j, arm in enumerate(arms):
                item = aligned.get('arms', {}).get(arm, {})
                sample = item.get('sample') or {}
                valid[i, j] = item.get('valid', False)
                stamps[i, j] = sample.get('received_monotonic_ns', 0)
                if valid[i, j]:
                    for key in values:
                        values[key][i, j*7:(j+1)*7] = sample[key]
        arrays.update({boundary+'_'+key: value for key, value in values.items()})
        arrays.update({boundary+'_valid': valid, boundary+'_receipt_ns': stamps,
                       boundary+'_cutoff_ns': cutoff, boundary+'_pair_valid': pair_valid})
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation avoids silently overwriting another exported subset.
    with output.open('xb') as stream:
        np.savez_compressed(stream, **arrays, arm_order=np.array(arms), joint_order=np.arange(1, 8),
                            unit=np.array('N*m'))
    print(f'{len(rows)} steps exported: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--arms', nargs='+', default=['left'])
    args = parser.parse_args()
    if not args.arms or len(set(args.arms)) != len(args.arms):
        parser.error('Choose distinct arms in desired output order')
    export(args.run, args.output, args.arms)

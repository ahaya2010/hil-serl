#!/usr/bin/env python3
"""Audit a completed learned A/B run against its full physics trajectory."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    root = args.run_dir
    report = json.loads((root/'report.json').read_text())
    if report['status'] != 'passed' or report['reset_count'] != 1:
        raise ValueError('Run must complete with exactly one initialization')
    expected = [(i, p) for i in range(1, report['requested_rounds']+1) for p in 'AB']
    if [(r['round'], r['station']) for r in report['insertions']] != expected:
        raise AssertionError('Wrong station order or number of insertions')
    if not all(r['inserted'] and r['withdrawn'] and r['withdrawal_clearance_m'] >= .025
               for r in report['insertions']):
        raise AssertionError('Incomplete insert/withdraw cycle')
    previous = None
    successes, sources = [], {}
    maximum_delta, maximum_force = 0., 0.
    rows = 0
    with (root/'trajectory.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            rows += 1
            if row['step'] != rows or row['reason'] not in ('running', 'success'):
                raise AssertionError('Missing step or unhandled termination')
            if row['source'] not in ('bc', 'pose_feedback'):
                raise AssertionError('Expert or unknown action source in learned run')
            sources[row['source']] = sources.get(row['source'], 0)+1
            if row['source'] == 'bc' and len(row['input_sha256']) != 64:
                raise AssertionError('Missing inference input digest')
            qpos = np.asarray(row['qpos'])
            if not np.isfinite(qpos).all() or row['maximum_joint_delta'] > .2:
                raise AssertionError('Nonfinite state or implausible joint jump')
            maximum_delta = max(maximum_delta, row['maximum_joint_delta'])
            maximum_force = max(maximum_force, row['peak_force_N'])
            if previous:
                np.testing.assert_allclose(row['simulation_time']-previous['simulation_time'],
                                           row['substeps']*.001, rtol=0, atol=1e-8)
                np.testing.assert_allclose(np.max(np.abs(qpos-previous['qpos'])),
                                           row['maximum_joint_delta'], rtol=0, atol=1e-12)
            if row['reason'] == 'success':
                if row['source'] != 'bc' or row['phase'] != 'INSERT_'+row['station']:
                    raise AssertionError('Success did not come from learned insertion')
                g = row['geometry']
                if not (g['shaft_clear'] and g['depth_m'] >= .0085 and g['lateral_m'] <= .00035
                        and max(g['tilt_rad'], g['yaw_rad']) <= np.deg2rad(1)):
                    raise AssertionError('Successful insertion violates geometric acceptance')
                successes.append((row['round'], row['station']))
            previous = row
    if successes != expected or rows != report['steps'] or maximum_force > 10:
        raise AssertionError('Trace disagrees with run report or force protection')
    if report['completed_rounds'] != report['requested_rounds']:
        raise AssertionError('Not all requested rounds completed')
    result = dict(status='passed', rounds=report['completed_rounds'], insertions=len(successes),
                  withdrawals=len(report['insertions']), reset_count=1, trajectory_steps=rows,
                  action_sources=sources, maximum_joint_delta_rad=maximum_delta, peak_force_N=maximum_force,
                  trajectory_sha256=hashlib.sha256((root/'trajectory.jsonl').read_bytes()).hexdigest(),
                  report_sha256=hashlib.sha256((root/'report.json').read_bytes()).hexdigest())
    (root/'audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

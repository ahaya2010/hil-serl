#!/usr/bin/env python3
"""Read a saved episode and report receipt timing; never connects to hardware."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))


def summarize(directory):
    directory = Path(directory)
    session = json.loads((directory / 'session.json').read_text())
    rows, actions = [], []
    # Diagnostics need only small numeric arrays and metadata, not gigabytes of RGB.
    for path in sorted(directory.glob('step-*.npz')):
        with np.load(path, allow_pickle=False) as data:
            rows.append(json.loads(str(data['metadata_json'])))
            actions.append(data['selected_action'])
    if len(rows) < 2:
        raise ValueError('At least two committed observations required')

    def stats(values):
        return dict(zip(('p50', 'p95', 'max'), map(float, np.percentile(values, [50, 95, 100]))))

    times = np.asarray([m['timing']['decision_monotonic_ns'] for m in rows], np.int64)
    if not np.all(np.diff(times) > 0):
        raise ValueError('Non-increasing decision time')
    result = dict(steps=len(rows), motion_enabled=session['motion_enabled'],
        exposure_synchronized=False, measured_hz=(len(rows)-1)*1e9/(times[-1]-times[0]),
        robot_age_ms=stats([m['timing']['robot']['age_ms'] for m in rows]),
        camera_receipt_skew_ms=stats([m['timing']['camera_receipt_skew_ms'] for m in rows]),
        lateness_ms=stats([m['tick']['lateness_ms'] for m in rows]),
        skipped_slots=sum(m['tick']['skipped_slots'] for m in rows), cameras={})
    for camera in rows[0]['timing']['cameras']:
        frames = [m['timing']['cameras'][camera] for m in rows]
        result['cameras'][camera] = dict(
            age_ms=stats([f['age_ms'] for f in frames]),
            bracket_gap_ms=stats([f['bracket_gap_ms'] for f in frames]),
            unique_frames=len({f['sequence'] for f in frames}),
            repeated=sum(f['repeated'] for f in frames))
    active = np.linalg.norm(actions, axis=1)>0
    ee_tcp = np.asarray(session['acquisition_config']['EE_T_TCP']).reshape(4, 4, order='F')
    position = np.array([(np.asarray(row['robot_raw']['O_T_EE']).reshape(4, 4, order='F')
                          @ ee_tcp)[:3, 3] for row in rows])
    control_session_path = directory / 'control-session.json'
    origin = position[0]
    if control_session_path.exists():
        control_session = json.loads(control_session_path.read_text())
        origin = np.asarray(control_session['resolved_limits']['reviewed_reference_pose'])[12:15]
        result['control_session'] = control_session
    wrench = np.array([row['robot_raw']['K_F_ext_hat_K'] for row in rows])
    result['motion'] = dict(
        duration_s=float((times[-1]-times[0])/1e9), nonzero_action_steps=int(active.sum()),
        nonzero_action_seconds_nominal=float(active.sum()/20),
        first_nonzero_action_after_s=float((times[np.flatnonzero(active)[0]]-times[0])/1e9) if active.any() else None,
        maximum_displacement_mm=float(np.linalg.norm(position-origin,axis=1).max()*1000),
        maximum_force_N=float(np.linalg.norm(wrench[:,:3],axis=1).max()),
        maximum_torque_Nm=float(np.linalg.norm(wrench[:,3:],axis=1).max()))
    if (directory/'episode.json').exists():
        result['completion'] = json.loads((directory/'episode.json').read_text())
    if (directory/'sensor-gaps.json').exists():
        gaps = json.loads((directory/'sensor-gaps.json').read_text())
        result['camera_pauses'] = dict(count=len(gaps),
            omitted_ticks=sum(gap['skipped_ticks'] for gap in gaps),
            recovered=sum('recovered_monotonic_ns' in gap for gap in gaps),
            record_frequency_includes_pauses=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.episode), indent=2))

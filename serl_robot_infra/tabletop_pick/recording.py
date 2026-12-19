"""Host-receipt association and qualification of stopped teaching references."""

import numpy as np


def associate_states(rows, pairs, d405_samples, zed_samples, max_gap_ms=60.):
    if len(rows) < 2 or not np.isfinite(max_gap_ms) or max_gap_ms <= 0:
        raise ValueError('Need at least two states and a positive association limit')
    times = np.asarray([row['host_received_monotonic_ns'] for row in rows], np.int64)
    if times[0] <= 0 or np.any(np.diff(times) <= 0):
        raise ValueError('State receipt times must increase')
    links = []
    for pair in pairs:
        link = dict(pair)
        for source, samples in [('d405', d405_samples), ('zed', zed_samples)]:
            stamp = samples[pair[f'{source}_index']]['host_received_monotonic_ns']
            index = int(np.argmin(np.abs(times - stamp)))
            gap_ms = abs(int(times[index]) - stamp) / 1e6
            if stamp < times[0] or stamp > times[-1] or gap_ms > max_gap_ms:
                raise ValueError('Camera receipt outside qualified robot-state coverage')
            link[f'{source}_state_index'] = index
            link[f'{source}_state_receipt_gap_ms'] = gap_ms
        links.append(link)
    if not links:
        raise ValueError('No paired frames for state association')
    # Include all robot samples between first and last images, not just linked ones.
    stamps = [samples[p[f'{source}_index']]['host_received_monotonic_ns']
              for p in pairs for source, samples in [('d405', d405_samples), ('zed', zed_samples)]]
    first = max(0, int(np.searchsorted(times, min(stamps))) - 1)
    last = min(len(rows), int(np.searchsorted(times, max(stamps))) + 1)
    selected = rows[first:last]
    q = np.asarray([r['q'] for r in selected], float)
    dq = np.asarray([r['dq'] for r in selected], float)
    pose = np.asarray([r['O_T_EE'] for r in selected], float)
    if q.shape != (len(selected), 7) or dq.shape != q.shape or pose.shape != (len(selected), 16):
        raise ValueError('Invalid state dimensions')
    if not all(np.isfinite(x).all() for x in [q, dq, pose]):
        raise ValueError('Nonfinite robot state')
    max_gap = float(np.max(np.diff(times[first:last])) / 1e6)
    stats = {'state_samples': len(rows), 'maximum_state_gap_during_images_ms': max_gap,
             'maximum_joint_range_rad': float(np.max(np.ptp(q, axis=0))),
             'maximum_abs_joint_speed_rad_s': float(np.max(np.abs(dq))),
             'maximum_EE_position_range_m': float(np.linalg.norm(np.ptp(pose[:, 12:15], axis=0))),
             'has_errors': any(r['has_errors'] for r in selected),
             'robot_modes': sorted(set(r['robot_mode'] for r in selected))}
    # libfranka RobotMode: 1=Idle, 5=UserStopped. A stopped robot is a valid
    # read-only teaching reference; this must never authorize motion or recovery.
    stats['idle_during_capture'] = stats['robot_modes'] == [1]
    stats['motion_authorized_by_recording'] = False
    stats['stationary_reference_qualified'] = bool(
        max_gap <= max_gap_ms and not stats['has_errors']
        and len(stats['robot_modes']) == 1 and stats['robot_modes'][0] in (1, 5)
        and stats['maximum_joint_range_rad'] <= .005
        and stats['maximum_abs_joint_speed_rad_s'] <= .01
        and stats['maximum_EE_position_range_m'] <= .002)
    return links, stats

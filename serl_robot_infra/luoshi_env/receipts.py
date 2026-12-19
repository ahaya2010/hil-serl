"""Validate action provenance before both online insertion and offline export."""

import numpy as np

from .contract import ARMS, CAMERAS, finite


def validate_transition(command, action, source, epoch, previous_timing, next_timing,
                        limits, *, simulated):
    action = finite(action, (12,), 'executed action')
    if (np.any(np.abs(action) > 1) or source not in ('human', 'policy')
            or type(epoch) is not int or epoch < 0):
        raise ValueError('Invalid action/source/epoch')
    sent_action = finite(command.get('action'), (12,), 'receipt action')
    if (not command.get('accepted') or type(command.get('sequence')) is not int
            or command.get('accepted_sequence') != command['sequence']
            or command.get('source') != source or command.get('control_epoch') != epoch
            or not np.allclose(action, sent_action, atol=1e-7, rtol=0)
            or (not simulated and not command.get('sent_to_robot'))):
        raise ValueError('Invalid/unconfirmed action provenance')
    start, end = previous_timing['decision_monotonic_ns'], next_timing['decision_monotonic_ns']
    if (not 35 <= (end-start)/1e6 <= 75
            or not start <= command['sent_monotonic_ns'] <= command['accepted_monotonic_ns'] <= end):
        raise ValueError('Invalid transition timing/command ordering')
    if set(command.get('arms', {})) != set(ARMS):
        raise ValueError('Both arm dispatch receipts required')
    for arm in ARMS:
        receipt = command['arms'][arm]
        if (receipt.get('sequence') != command['sequence'] or receipt.get('control_epoch') != epoch
                or not command['sent_monotonic_ns'] <= receipt['dispatched_monotonic_ns'] <= command['accepted_monotonic_ns']
                or (not simulated and not receipt.get('dispatched_to_sdk'))
                or next_timing['arms'][arm]['host_received_monotonic_ns'] < receipt['dispatched_monotonic_ns']):
            raise ValueError('Invalid dual-arm dispatch/epoch or pre-action next feedback')
    for timing in (previous_timing, next_timing):
        now = timing['decision_monotonic_ns']
        for kind, keys, bound in (('arms', ARMS, 'state_age_ms'),
                                  ('grippers', ARMS, 'gripper_age_ms'),
                                  ('cameras', CAMERAS, 'camera_age_ms')):
            if set(timing.get(kind, {})) != set(keys):
                raise ValueError('Missing dual-arm timing source: ' + kind)
            stamps = []
            for key in keys:
                stamp = timing[kind][key]['host_received_monotonic_ns']
                age = (now-stamp)/1e6
                if not 0 <= age <= limits[bound]:
                    raise ValueError('Stale/future observation: ' + kind + '.' + key)
                stamps.append(stamp)
            skew_key = {'arms': 'arm_skew_ms', 'cameras': 'camera_skew_ms'}.get(kind)
            if skew_key and (max(stamps)-min(stamps))/1e6 > limits[skew_key]:
                raise ValueError('Observation source skew: ' + kind)

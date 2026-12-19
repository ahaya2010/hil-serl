#!/usr/bin/env python3
"""Cross-check keyboard command events, video frames and acknowledged replay."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--require-human', action='store_true')
    args = parser.parse_args()
    from serl_launcher.utils.sim_online import load_chunks
    root = args.run_dir
    config = json.loads((root/'config.json').read_text())
    commit = json.loads((root/'commit.json').read_text())
    general = json.loads((root/'audit.json').read_text())
    assert general['status'] == 'passed'
    assert config['intervention'] == 'keyboard'
    events = [json.loads(line) for line in (root/'keyboard_events.jsonl').read_text().splitlines()]
    by_id = {event['event_id']: event for event in events}
    assert len(by_id) == len(events)
    assert all(event['synthetic'] == config['keyboard_test'] for event in events)
    rows = [row for chunk in load_chunks(commit['parts']) for row in chunk
            if row['audit']['transition_id'] >= config['start_actor_steps']]
    segments = set()
    station_segments = {}
    for row in rows:
        audit = row['audit']
        event = by_id[audit['input_event_id']]
        real_source = 'glfw_mouse' if config.get('keyboard_mode') == 'mouse' else 'glfw_keyboard'
        assert audit['input_source'] == ('synthetic' if config['keyboard_test'] else real_source)
        if audit['corrected']:
            assert event['event'] == 'command'
            assert audit['segment_id'] == event['segment_id']
            assert audit['intervention_source'] == 'human'
            if config.get('keyboard_mode') == 'mouse':
                target = by_id[audit['target_event_id']]
                assert target['event'] == 'mouse_target' and target['execute']
                assert target['event_id'] < event['event_id']
                assert audit['control_method'] == 'human_target_pose_feedback'
            # A workspace rejection can execute zero instead of the requested action.
            if audit['reason'] != 'workspace_or_joint_limit':
                np.testing.assert_array_equal(row['actions'], np.array(event['action'], np.float32))
            segments.add(audit['segment_id'])
            station_segments.setdefault(audit.get('active_port'), set()).add(audit['segment_id'])
        else:
            assert audit['segment_id'] is None
            assert audit['intervention_source'] == 'none'
    capture = cv2.VideoCapture(str(root/'keyboard.mp4'))
    count = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        assert frame.shape == (720, 1280, 3)
        count += 1
    capture.release()
    assert count == len(rows)
    assert [row['audit']['video_frame'] for row in rows] == list(range(count))
    starts = {event['segment_id'] for event in events if event['event'] == 'segment_start'}
    ends = {event['segment_id'] for event in events if event['event'] == 'segment_end'}
    assert segments <= starts & ends
    buffer_path = root/'keyboard_buffer_audit.json'
    buffer_audit = json.loads(buffer_path.read_text()) if buffer_path.exists() else None
    correction_count = sum(row['audit']['corrected'] for row in rows)
    buffers_verified = bool(buffer_audit and buffer_audit['status'] == 'passed' and
                            buffer_audit['corrected_transitions_matched'] ==
                            dict(online=correction_count, demo=correction_count))
    passed = len(segments) >= 20 and not config['keyboard_test'] and buffers_verified
    if config.get('exp_name') == 'usb_dual_online':
        passed = passed and all(station_segments.get(port) for port in ('A', 'B'))
    report = dict(engineering='passed', human_acceptance='passed' if passed else 'pending',
                  input_device='mouse' if config.get('keyboard_mode') == 'mouse' else 'keyboard',
                  synthetic=config['keyboard_test'], segments=len(segments), transitions=len(rows),
                  corrections=correction_count, all_corrections_in_both_buffers=buffers_verified,
                  station_segments={str(k):len(v) for k,v in station_segments.items()},
                  video_frames=count, event_action_video_alignment=True,
                  online_demo_audit=general['replay_frame_matches'])
    (root/'keyboard_audit.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if args.require_human and not passed:
        raise SystemExit('Human acceptance requires at least 20 real keyboard segments')


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Prepare an unreviewed mounting draft and audit the live pipeline without devices."""

import argparse
import copy
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'serl_robot_infra'))

import numpy as np

from luoshi_env.contract import load_config, validate_config
from luoshi_env.controls import InjectedKeys, map_axes
from luoshi_env.data import buffer_routes, episode_transitions, export_dataset
from luoshi_env.env import DualHILEnv, OperatorExit
from luoshi_env.replay import audit_buffers, commit_buffers, read_committed
from luoshi_sim.layout import BASES, BASE_ROTATIONS
from usb_insertion.recording import atomic_json


def installation_draft(path):
    if path.exists():
        raise FileExistsError(path)
    draft = json.loads((ROOT / 'configs/luoshi_dual_hil/ar5.example.json').read_text())
    draft['output_dir'] = str(ROOT / 'runs/luoshi_hil/pedestal/episodes')
    draft['calibration_id'] = 'pedestal-photo-candidate-NOT-CALIBRATED'
    draft['task_version'] = 'ar5-pedestal-preheld-insert-v1-unreviewed'
    draft['installation_notes'] = {
        'user_dimensions': 'mount height 1.3 m; base-origin separation 0.08 m',
        'rotation': 'photo candidate only; flange clocking and SDK left/right identity unmeasured',
        'input': 'candidate input axes aligned to world; physical SpaceMouse axes/signs still unmeasured',
        'workspace': 'inherited template bounds in robot base coordinates; MUST measure before live review',
        'tcp': 'inherited identity placeholders; MUST measure actual AG fingers and preheld tool',
    }
    for side in ('left', 'right'):
        matrix = np.eye(4)
        matrix[:3, :3], matrix[:3, 3] = BASE_ROTATIONS[side], BASES[side]
        draft['world_T_base'][side] = matrix.tolist()
        draft['driver']['arms'][side]['world_T_base'] = matrix.tolist()
        mapping = draft['teleop']['mapping'][side]
        mapping['base_R_input'] = BASE_ROTATIONS[side].T.tolist()
        for axis in np.eye(6):
            mapped = map_axes(axis, mapping)
            world = np.r_[BASE_ROTATIONS[side] @ mapped[:3], BASE_ROTATIONS[side] @ mapped[3:]]
            np.testing.assert_allclose(world, axis * np.asarray(mapping['gain']), atol=1e-7)
    validate_config(draft)
    try:
        validate_config(draft, live=True)
    except ValueError as error:
        rejection = str(error)
    else:
        raise AssertionError('Unreviewed draft must not pass live validation')
    atomic_json(path, draft)
    return dict(path=str(path.resolve()), offline_valid=True, live_rejected=rejection,
                observation_driver_frames_match=True, twelve_axis_roundtrips_passed=True)


def record_case(config, case, *, mode='online'):
    class Keys(InjectedKeys):
        def poll(self):
            # The timeout label is injected only after the environment stops.
            if case == 'timeout' and getattr(env, 'steps', 0) >= 20:
                return ['f']
            return super().poll()

    keys = Keys()
    env = DualHILEnv(config, mode=mode, keys=keys)
    keys.push('s')
    final_transition = None
    try:
        env.reset()
        for step in range(22):
            if mode == 'online':
                if step == 0:
                    keys.push('p')
                elif step == 2:
                    keys.push('t')
            if step == 5 and case != 'timeout':
                keys.push({'success': 'y', 'failure': 'f', 'abort': 'q'}[case])
            try:
                _, reward, term, trunc, info = env.step(np.zeros(12, np.float32))
            except OperatorExit:
                if case != 'abort':
                    raise
                break
            if term or trunc:
                final_transition = dict(reward=reward, terminated=term, truncated=trunc,
                                        timeout=info['timeout'])
                break
        else:
            raise AssertionError('Expected terminal or aborted episode')
    finally:
        env.close()
    path = env.last_episode
    final = json.loads((path / 'episode.json').read_text())
    if case == 'abort':
        assert final['outcome'] == 'aborted'
        try:
            episode_transitions(path, allow_synthetic=True)
        except ValueError:
            pass
        else:
            raise AssertionError('An unlabelled aborted episode must not enter replay')
        return path, [], dict(case=case, raw_preserved=True, excluded_from_training=True,
                              steps=final['steps'])
    _, _, rows = episode_transitions(path, allow_synthetic=True)
    assert rows[-1]['masks'] == 0 and rows[-1]['dones']
    assert rows[-1]['rewards'] == int(case == 'success')
    assert final_transition['terminated'] and not final_transition['truncated']
    assert final_transition['timeout'] == (case == 'timeout')
    if mode == 'online':
        assert {row['infos']['action_source'] for row in rows} == {'policy', 'human'}
    return path, rows, dict(case=case, mode=mode, steps=len(rows), terminal_mask=0,
                           **final_transition, outcome=final['outcome'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--draft-config', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.draft_config.exists():
        raise FileExistsError('Choose new output and draft paths; previous evidence is preserved')
    args.output.mkdir(parents=True)
    draft = installation_draft(args.draft_config)
    config = load_config(ROOT / 'configs/luoshi_dual_hil/synthetic.json')
    config['output_dir'] = str((args.output / 'episodes').resolve())
    config['max_episode_seconds'] = 1
    config['task_version'] = 'preflight-manual-finite-horizon-v1'
    cases, paths, online = [], [], []
    for case in ('success', 'failure', 'timeout', 'abort'):
        path, rows, result = record_case(config, case)
        paths.append(path)
        online.extend(rows)
        cases.append(result)
    for _ in range(3):
        path, _, result = record_case(config, 'success', mode='collect')
        paths.append(path)
        cases.append(result)
    exported = export_dataset(paths, args.output / 'dataset', validation_episodes=1,
                              test_episodes=1, allow_synthetic=True)
    assert all(len(v['episodes']) == 1 for v in exported['bc_exports'].values())
    corrections = [copy.deepcopy(buffer_routes(row)[1]) for row in online
                   if buffer_routes(row)[1] is not None]
    commit_buffers(args.output / 'replay', dict(step=len(online)-1, online=copy.deepcopy(online),
                                               demo=copy.deepcopy(corrections)))
    audit = audit_buffers(args.output / 'replay')
    assert len(read_committed(args.output / 'replay', 'buffer')) == len(online)
    assert len(read_committed(args.output / 'replay', 'demo_buffer')) == len(corrections)
    result = dict(status='passed', hardware_opened=False, human_participated=False,
        source='synthetic software audit, not MuJoCo or real robot', installation_draft=draft,
        live_contract='manual-label finite-horizon v1: success/failure/labelled timeout terminal; abort excluded',
        cases=cases, replay=audit, dataset_splits={k: v['transitions'] for k,v in exported['bc_exports'].items()},
        blockers=['AG-160-95-W-S actual protocol/hold/feedback test', 'installation rotations and SDK arm identities',
                  'TCP, payload/gravity and reachable workspace', 'camera mounting/serials/timestamps',
                  'physical mouse direction/stop/handback', 'real reward classifier and online learner acceptance'])
    atomic_json(args.output / 'report.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

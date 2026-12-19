#!/usr/bin/env python3
"""Export an explicitly labelled, complete motion episode to HIL-SERL transitions.

Read-only/synthetic recordings are diagnostics and cannot become demonstrations.
"""

import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'serl_robot_infra'))

import numpy as np

from usb_insertion.recording import atomic_json, read_steps


def export(directory, output, outcome):
    directory, output = Path(directory), Path(output)
    session=json.loads((directory/'session.json').read_text())
    final=json.loads((directory/'episode.json').read_text())
    if session.get('simulated') or not session.get('motion_enabled') or session.get('hold_only'):
        raise ValueError('Read-only/synthetic/hold-check data is not a demonstration')
    if final['outcome']=='aborted':
        raise ValueError('Aborted episode requires separate review, not automatic demo export')
    if outcome not in ('success','failure'):
        raise ValueError('Explicit human outcome required')
    control_session_path = directory/'control-session.json'
    control_session = json.loads(control_session_path.read_text()) if control_session_path.exists() else None
    if (session.get('limits') or {}).get('profile') in ('wide-teleop-v1', 'wide-teleop-v2') and control_session is None:
        raise ValueError('Wide teleoperation requires its captured TCP origin and resolved workspace')
    live_gripper = session.get('gripper_source') == 'live_franka_hand'
    total = final['steps']
    if type(total) is not int or total < 2:
        raise ValueError('Incomplete episode')
    keys=('state','wrist_1','side_policy','side_classifier')
    # Raw RGB/depth costs several GB/minute. Export only policy arrays, keeping
    # one adjacent pair instead of retaining the entire raw recording in RAM.
    rows = iter(read_steps(directory, array_keys=(*keys, 'selected_action', 'gripper_action')))
    previous = next(rows, None)
    if previous is None:
        raise ValueError('Incomplete episode')
    transitions=[]
    omitted=[]
    gaps=[]
    seen = 1
    for index, following in enumerate(rows):
        (arrays, meta), (next_arrays, next_meta) = previous, following
        previous = following
        seen += 1
        if meta.get('terminal_observation') or seen > total:
            raise ValueError('Unexpected extra observations after terminal step')
        command=meta['command']
        if not command.get('accepted') or not command.get('sent_to_robot'):
            raise ValueError('Every training action must have a native acknowledgement')
        interval=(next_meta['timing']['decision_monotonic_ns']-meta['timing']['decision_monotonic_ns'])/1e6
        gap = next_meta.get('observation_gap_before')
        if gap is not None:
            start = gap.get('started_monotonic_ns', 0)
            end = gap.get('recovered_monotonic_ns', 0)
            ticks = gap.get('skipped_ticks', 0)
            first, last = gap.get('first_command_sequence'), gap.get('last_command_sequence')
            if (not meta['timing']['decision_monotonic_ns'] < start < end
                    or end != next_meta['timing']['decision_monotonic_ns']
                    or not isinstance(ticks, int) or ticks <= 0
                    or gap.get('hold_commands_acknowledged') != ticks
                    or first != command['sequence']+1 or last != first+ticks-1
                    or next_meta['command'].get('sequence') != last+1):
                raise ValueError('Invalid observation-gap provenance')
        if (not 35<=interval or (interval>75 and gap is None) or meta['tick']['skipped_slots']):
            raise ValueError('Non-contiguous 20 Hz transition')
        # Train the Cartesian input to this exact IK adapter. J*dq is only a
        # local projection of the joint target; feeding it through IK a second
        # time changes the demonstrated command, especially near singularities.
        action=np.asarray(arrays['selected_action'],np.float32)
        if action.shape!=(6,) or not np.isfinite(action).all() or np.max(np.abs(action))>1.001:
            raise ValueError('Invalid acknowledged action')
        if (command.get('accepted_sequence') != command.get('sequence')
                or not np.allclose(action, command.get('action'), atol=1e-7, rtol=0)):
            raise ValueError('Action does not match its acknowledged command')
        if not command.get('enabled') and np.any(action):
            raise ValueError('Disabled command contains nonzero training action')
        if live_gripper:
            for observed, details in ((arrays, meta), (next_arrays, next_meta)):
                feedback = details.get('gripper', {})
                receipt = feedback.get('received_ns', 0)
                cutoff = details['timing']['decision_monotonic_ns']
                if (not receipt or not 0 <= cutoff-receipt <= 150_000_000 or
                        not np.isclose(observed['state'][0, 18], feedback.get('width_m', np.nan), atol=1e-6)):
                    raise ValueError('Missing/stale/mismatched measured gripper width')
            grip = float(arrays.get('gripper_action', np.nan))
            event = meta.get('gripper_command')
            if grip not in (-1., 0., 1.):
                raise ValueError('Invalid discrete gripper action')
            if event and event.get('command') == 'stop':
                raise ValueError('Gripper-stop episode needs review; stop is not a training open/close action')
            if grip and (not event or not event.get('accepted') or
                         event.get('command') != ('close' if grip > 0 else 'open')):
                raise ValueError('Gripper action lacks matching acknowledgement')
            if not grip and event:
                raise ValueError('Unrepresented gripper command')
            action = np.r_[action, np.float32(grip)]
        terminal=index==total-2
        if gap is not None:
            if terminal:
                raise ValueError('Observation gap cannot replace the terminal transition')
            gaps.append(dict(step=index, missing_ticks=gap['skipped_ticks'],
                             interval_ms=interval, reason='+'.join(gap.get('reasons', ['camera_recovery']))))
            continue  # Never connect observations across a missing image interval.
        # A fallback acknowledges receipt while the previous plan brakes.
        # Keep the raw frame, but never train its unapplied requested action.
        # Remaining transitions still use their own adjacent observations;
        # do not bridge the gap or move the terminal reward to an earlier step.
        if command.get('command_applied', True) is False:
            if terminal:
                raise ValueError('Terminal command was not applied; finish with a settled hold first')
            omitted.append(dict(step=index, sequence=command['sequence'],
                                reason=command.get('planner_status', 'not_applied')))
            continue
        transitions.append(dict(observations={k:arrays[k].copy() for k in keys},
            actions=np.clip(action,-1,1),next_observations={k:next_arrays[k].copy() for k in keys},
            rewards=float(terminal and outcome=='success'), masks=float(not terminal), dones=terminal,
            infos=dict(intervene_action=action.copy(),intervention_source='human',
                       timing=copy.deepcopy(meta['timing']),command=copy.deepcopy(command),
                       gripper_command=copy.deepcopy(meta.get('gripper_command')))))
    if seen != total:
        raise ValueError('Incomplete episode')
    if not previous[1].get('terminal_observation'):
        raise ValueError('Missing observation after the last action')
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    temporary=output.with_suffix(output.suffix+'.tmp')
    with temporary.open('xb') as stream:
        pickle.dump(transitions,stream,protocol=pickle.HIGHEST_PROTOCOL)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(output)
    atomic_json(output.with_suffix(output.suffix+'.json'),dict(source=str(directory.resolve()),
        outcome=outcome,label_source='human_cli',transitions=len(transitions),schema='hil-serl-transition',
        omitted_unapplied_commands=omitted,
        omitted_observation_gaps=gaps,
        action_semantics=session.get('action_semantics', 'normalized_base_cartesian_input_to_fr3_usb_ik'),
        action_dimensions=7 if live_gripper else 6,
        gripper_action_mapping=session.get('gripper_action_mapping'),
        source_sha256=session.get('source_sha256'),
        acquisition_config=session.get('acquisition_config'),limits=session.get('limits'),
        control_session=control_session,
        policy_hz=session['policy_hz'],exposure_synchronized=False))
    return len(transitions)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--outcome',choices=['success','failure'],required=True)
    args=parser.parse_args()
    print(export(args.episode,args.output,args.outcome))

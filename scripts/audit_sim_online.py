#!/usr/bin/env python3
"""Audit saved MuJoCo transitions, policy broadcasts, replay frames and commits."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle

import numpy as np


def check_policy_action(row, task_config):
    """Reconstruct controller workspace clipping from the recorded measured pose."""
    from scipy.spatial.transform import Rotation
    from nubelax.policy_schema import accept_action, fixture_transform, WorkspaceViolation
    audit = row['audit']
    if audit['corrected']:
        return
    state = row['observations']['state'][0]
    try:
        expected, _, _ = accept_action(
            audit['proposed_action'], state[:3], Rotation.from_euler('xyz', state[3:6]).as_matrix(),
            fixture_transform(task_config), task_config['workspace_low'], task_config['workspace_high'],
            task_config['action_scale'])
    except WorkspaceViolation:
        assert audit['reason'] == 'workspace_or_joint_limit' and audit['physical_substeps'] == 0
        expected = np.zeros(6, np.float32)
    # Pose is stored as float32; reconstructing a workspace clipping fraction
    # loses up to a few 1e-5 of normalized action at the 2 mm action scale.
    np.testing.assert_allclose(row['actions'], expected, atol=3e-5, rtol=0)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    args=p.parse_args()
    from serl_launcher.utils.sim_online import load_chunks
    from serl_launcher.utils.offline_training import sha256,write_json
    root=args.run_dir.resolve()
    config=json.loads((root/'config.json').read_text())
    task_config=json.loads(Path(config['task_config_path']).read_text())
    commit=json.loads((root/'commit.json').read_text())
    learner=json.loads((root/'learner_summary.json').read_text())
    actor=json.loads((root/'actor_summary.json').read_text())
    assert sha256(Path(commit['checkpoint'])/'state.msgpack')==commit['state_sha256']
    rows=[]
    for batch in load_chunks(commit['parts']):rows.extend(batch)
    ids=[r['audit']['transition_id'] for r in rows]
    assert ids==list(range(commit['actor_steps'])), 'Missing, duplicate or reordered transition IDs'
    corrected=[r for r in rows if r['audit']['corrected']]
    assert len(corrected)==commit['corrections']==learner['acknowledged_corrections']
    assert actor['total_steps']==learner['acknowledged_transitions']==len(rows)
    keys=('wrist_1','wrist_2','state')
    for i,row in enumerate(rows):
        audit=row['audit']
        assert row['masks']==float(not audit['terminated'])
        assert row['dones']==bool(audit['terminated'] or audit['truncated'] or audit['checkpoint_boundary'] or audit.get('replay_frame_boundary'))
        assert row['rewards']==float(audit['succeed'])
        assert np.isfinite(row['actions']).all() and np.max(np.abs(row['actions']))<=1
        assert audit['next_observation_timestamp_ns']>=audit['observation_timestamp_ns']
        previous = rows[i-1]['audit'] if i else None
        if previous and not (previous['terminated'] or previous['truncated'] or previous['checkpoint_boundary']):
            for key in keys:np.testing.assert_array_equal(rows[i-1]['next_observations'][key],row['observations'][key])
        check_policy_action(row, task_config)
    def read_lines(path):return [json.loads(line) for line in path.read_text().splitlines()]
    sent={(r['version'],r['sha256']) for r in read_lines(root/'networks_sent.jsonl')}
    received=read_lines(root/'networks_received.jsonl')
    assert all((r['version'],r['sha256']) in sent for r in received)
    applied={(r['version'],r['sha256']) for r in received}
    new=[r for r in rows if r['audit']['transition_id']>=config['start_actor_steps']]
    assert all((r['audit']['policy_version'],r['audit']['policy_sha256']) in applied for r in new)
    assert max(r['audit']['policy_version'] for r in new)>config['start_updates']
    # Match samples from actual learner buffers against raw source frames/actions.
    with open(config['demo_path'],'rb') as stream:initial_demo=pickle.load(stream)
    prefilled=[]
    if config.get('prefill_manifest'):
        from nubelax_sim.recovery import load_recovery_replay
        assert sha256(config['prefill_manifest']) == config['prefill_manifest_sha256']
        for batch in load_recovery_replay(config['prefill_manifest']):
            prefilled.extend(batch)
        assert len(prefilled) == learner['prefilled_transitions']
    sources={'online':prefilled+rows,'demo':initial_demo+[dict(r,dones=True) for r in corrected]}
    with (root/'replay_samples.pkl').open('rb') as stream:samples=pickle.load(stream)
    matches={}
    for group,source in sources.items():
        by_state=defaultdict(list)
        for row in source:by_state[row['observations']['state'].tobytes()].append(row)
        batch=samples[group]
        for index,state in enumerate(batch['observations']['state']):
            candidates=by_state[state.tobytes()]
            def same(row):
                return (all(np.array_equal(batch[part][key][index],row[part][key])
                            for part in ('observations','next_observations') for key in keys) and
                        all(np.array_equal(batch[key][index],row[key])
                            for key in ('actions','rewards','masks','dones')))
            assert any(same(row) for row in candidates), f'{group} replay observation/action mismatch'
        matches[group]=len(batch['actions'])
    updates=read_lines(root/'updates.jsonl')
    assert len(updates)==learner['total_updates']-config['start_updates']
    assert all(r['state_step']==r['update']*config['cta_ratio'] for r in updates)
    episodes=read_lines(root/'episodes.jsonl')
    reset_seeds=[r['seed'] for r in episodes if r['event']=='reset']
    assert len(set(reset_seeds))==len(reset_seeds)
    reasons=Counter(r['audit']['reason'] for r in new if r['audit']['terminated'] or r['audit']['truncated'] or r['audit']['checkpoint_boundary'])
    completion={}
    for label,flag in [(config['intervention'],True),('autonomous',False)]:
        ended=[r for r in new if (r['audit']['terminated'] or r['audit']['truncated'] or r['audit']['checkpoint_boundary']) and r['audit']['corrected']==flag]
        completion[label]={'ended_episodes':len(ended),'successes':sum(r['audit']['succeed'] for r in ended),
                           'checkpoint_truncations':sum(r['audit']['checkpoint_boundary'] and not r['audit']['terminated'] and not r['audit']['truncated'] for r in ended)}
    report=dict(status='passed',total_transitions=len(rows),new_transitions=len(new),
        corrections=len(corrected),autonomous_transitions=len(rows)-len(corrected),
        physical_substeps=sum(r['audit'].get('physical_substeps',0) for r in new),
        zero_substep_rejections=sum(r['audit'].get('physical_substeps',1)==0 for r in new),
        maximum_force_N=max(r['audit']['peak_force'] for r in new),
        terminated=sum(r['audit']['terminated'] for r in new),
        physics_time_limits=sum(r['audit']['truncated'] for r in new),termination_reasons=dict(reasons),
        episode_results=completion,seed_count=len(reset_seeds),replay_frame_matches=matches,
        station_transitions=dict(Counter(r['audit'].get('active_port', 'unspecified') for r in new)),
        station_successes=dict(Counter(r['audit'].get('active_port', 'unspecified') for r in new if r['audit']['succeed'])),
        received_networks=len(received),applied_policy_versions=sorted({r['audit']['policy_version'] for r in new}),
        outer_updates=len(updates),optimizer_step=learner['state_step'],
        update_coverage_seconds=learner['update_coverage_seconds'],
        replay_hashes_checked=True,checkpoint_sha256=commit['state_sha256'])
    write_json(root/'audit.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

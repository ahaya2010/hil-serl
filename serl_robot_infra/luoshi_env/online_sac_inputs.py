"""Prepare visual-reward views while preserving critic/BC held-out episodes."""
import json
from pathlib import Path

from .episodes import file_hash
from .reward_inference import load_acceptance, VisualInsertionModel
from .live_replay import VisualReplayLoader
from usb_insertion.recording import atomic_json


def prepare_inputs(profile, buffers, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output/'episode-results').mkdir()
    bc = json.loads((Path(profile['bc_checkpoint'])/'metadata.json').read_text())
    critic = json.loads((Path(profile['critic_checkpoint'])/'metadata.json').read_text())
    frozen = critic['data_split']
    groups = frozen['groups']
    split = dict(demo_train=groups['demo_train'], demo_validation=groups['demo_validation'],
        demo_test=groups['demo_test'], online_train=groups['failure_train'],
        online_validation=groups['failure_validation'], commit_sha256=frozen['commit_sha256'],
        online_outcomes={eid:'failure' for eid in groups['failure_train']+groups['failure_validation']},
        seed=43, training_ranges=frozen['training_ranges'])
    for eid, sha in split['commit_sha256'].items():
        if file_hash(Path(buffers)/'commits'/(eid+'.json')) != sha:
            raise ValueError('Pretraining source changed: '+eid)
    original = json.loads(Path(profile['demo_prefixes']).read_text())
    approval = load_acceptance(profile['reward_acceptance'], bc['contract'])
    if original['classifier_sha256'] != approval['checkpoint_sha256']:
        raise ValueError('Demo prefix and live classifier differ')
    manifest = dict(original, episodes={})
    model = VisualInsertionModel(approval['checkpoint'], bc['contract'])
    loader = VisualReplayLoader(buffers,output/'visual-relabels',model,approval,1,['wrist_left'],ranges=frozen['training_ranges'])
    audit = dict(status='completed',results=[])
    online_ids = set(split['online_train']+split['online_validation'])
    ids = [eid for g in ('demo_train','demo_validation','demo_test','online_train','online_validation') for eid in split[g]]
    for i,eid in enumerate(ids):
        entry=dict(episode_id=eid,commit_sha256=split['commit_sha256'][eid])
        try:
            loader(entry)
            info=json.loads((output/'visual-relabels'/(eid+'.json')).read_text())
            prefix=dict(info['prefix'],commit_sha256=entry['commit_sha256'])
            prefix['reward_source']='operator_accepted_visual_insertion' if approval['status']=='operator_accepted' else 'validated_visual_insertion'
        except ValueError as exc:
            prefix=dict(eligible=False,reason=str(exc),commit_sha256=entry['commit_sha256'])
        manifest['episodes'][eid]=prefix
        atomic_json(output/'episode-results'/(eid+'.json'),prefix)
        if eid in online_ids:
            audit['results'].append(dict(**entry,outcome='failure',eligible=prefix['eligible']))
        atomic_json(output/'progress.json',dict(completed=i+1,total=len(ids)))
        print(f'Visual initial replay {i+1}/{len(ids)} {eid}: eligible={prefix["eligible"]}',flush=True)
    atomic_json(output/'prefixes.json',manifest)
    atomic_json(output/'audit.json',audit)
    atomic_json(output/'partitions.json',dict(contract=bc['contract'],
        initialization=dict(parent_sha256=bc['state_sha256']),training_data=split))
    atomic_json(output/'ready.json',dict(status='prepared',profile=profile,
        source_critic_metadata_sha256=file_hash(Path(profile['critic_checkpoint'])/'metadata.json'),
        eligible_online=sum(r['eligible'] for r in audit['results']),total_online=len(online_ids)))

"""Human-reviewed insertion rewards for explicitly offline SAC diagnostics."""
import json
from pathlib import Path

from .episodes import file_hash
from .insertion_task import SCHEMA, annotated_prefix
from .reward_annotations import build_catalog
from usb_insertion.recording import atomic_json


def prepare_human_manifest(annotations, buffers, output):
    annotations, buffers, output = map(Path, (annotations, buffers, output))
    if output.exists():
        raise FileExistsError('Choose a new manifest directory')
    catalog, excluded = build_catalog(buffers)
    entries, snapshots, contracts = {}, {}, set()
    for path in sorted(annotations.glob('*.json')):
        annotation = json.loads(path.read_text())
        eid = annotation['episode_id']
        if eid not in catalog:
            raise ValueError('Annotated episode is not eligible: ' + eid)
        marker = buffers / 'commits' / (eid + '.json')
        commit = json.loads(marker.read_text())
        if (annotation.get('schema') != 'luoshi-visual-stage-labels-v1'
                or annotation.get('inserted_intervals_complete') is not True
                or annotation['commit_sha256'] != file_hash(marker)
                or (Path(annotation['run']) / 'episode').resolve() != Path(commit['episode_path']).resolve()
                or eid in entries):
            raise ValueError('Incomplete, duplicate or changed annotation: ' + eid)
        if annotation.get('no_insertions') and annotation['ranges']:
            raise ValueError('No-insertion flag conflicts with intervals')
        entry = annotated_prefix(annotation, commit['final']['steps'])
        entries[eid] = dict(entry, commit_sha256=annotation['commit_sha256'],
                           raw_steps=commit['final']['steps'], annotation_file=eid+'.json',
                           annotation_sha256=file_hash(path))
        snapshots[eid+'.json'] = path.read_bytes()
        contracts.add(commit['contract_sha256'])
    if len(contracts) != 1 or not entries:
        raise ValueError('Require annotated episodes with one contract')
    output.mkdir(parents=True)
    (output / 'annotations').mkdir()
    for name, raw in snapshots.items():
        (output / 'annotations' / name).write_bytes(raw)
    document = dict(schema=SCHEMA, task='insertion_only',
        reward_kind='human_insertion_annotation', experimental_offline=True,
        reward_validation_status='human_reviewed_not_visual_acceptance',
        contract_sha256=contracts.pop(), episodes=entries, excluded=excluded,
        raw_data_modified=False, visual_reward_active=False)
    atomic_json(output / 'prefixes.json', document)
    return load_human_manifest(output / 'prefixes.json', buffers)


def load_human_manifest(path, buffers):
    """Recompute each prefix from frozen human labels; never accept a forged reward."""
    path, buffers = Path(path), Path(buffers)
    document = json.loads(path.read_text())
    if (document.get('schema') != SCHEMA or document.get('task') != 'insertion_only'
            or document.get('reward_kind') != 'human_insertion_annotation'
            or document.get('experimental_offline') is not True):
        raise ValueError('Require an offline human insertion manifest')
    if not document['episodes']:
        raise ValueError('Empty human insertion manifest')
    for eid, entry in document['episodes'].items():
        if Path(eid).name != eid or entry['annotation_file'] != eid+'.json':
            raise ValueError('Invalid annotation identity')
        marker = buffers / 'commits' / (eid+'.json')
        annotation_path = path.parent / 'annotations' / entry['annotation_file']
        if file_hash(marker) != entry['commit_sha256'] or file_hash(annotation_path) != entry['annotation_sha256']:
            raise ValueError('Human reward evidence changed: ' + eid)
        commit = json.loads(marker.read_text())
        annotation = json.loads(annotation_path.read_text())
        if (commit['contract_sha256'] != document['contract_sha256']
                or commit['final']['steps'] != entry['raw_steps']
                or annotation['episode_id'] != eid
                or annotation['commit_sha256'] != entry['commit_sha256']
                or annotation.get('inserted_intervals_complete') is not True
                or (annotation.get('no_insertions') and annotation['ranges'])):
            raise ValueError('Human reward identity mismatch: ' + eid)
        expected = annotated_prefix(annotation, entry['raw_steps'])
        if any(entry.get(k) != v for k, v in expected.items()):
            raise ValueError('Human insertion prefix differs from labels: ' + eid)
    return document

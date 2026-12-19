"""Read-only replay catalog and versioned human visual annotations. No robot IO."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from .episodes import file_hash
from .visual_reward import validate_ranges
from usb_insertion.recording import atomic_json


def build_catalog(buffers, audit=None, frozen_split=None):
    audit_rows = {}
    if audit:
        audit_rows = {r['episode_id']: r for r in json.loads(Path(audit).read_text())['results']
                      if r.get('episode_id')}
    previous_roles = {}
    if frozen_split:
        split = json.loads(Path(frozen_split).read_text())
        for role, ids in split['groups'].items():
            previous_roles.update({eid: role for eid in ids})
    entries, excluded = {}, []
    for marker in sorted((Path(buffers) / 'commits').glob('*.json')):
        try:
            m = json.loads(marker.read_text())
            eid = m['episode_id']
            if marker.stem != eid or Path(eid).name != eid:
                raise ValueError('Invalid episode ID')
            if m.get('schema') != 'luoshi-hil-v2' or m['backend'] != 'live':
                raise ValueError('Not a current live recording')
            mode, final = m['mode'], m['final']
            if mode not in ('demo', 'online') or final['outcome'] not in ('success', 'failure'):
                raise ValueError('Incomplete or unsupported episode')
            episode = Path(m['episode_path'])
            run = episode.parent
            report = json.loads((run / 'report.json').read_text())
            if report['status'] != 'passed':
                raise ValueError('Recording status is not passed')
            if file_hash(episode / 'session.json') != m['session_sha256']:
                raise ValueError('Session hash changed')
            session = json.loads((episode / 'session.json').read_text())
            if session['episode_id'] != eid or session['mode'] != mode:
                raise ValueError('Session identity differs from replay')
            steps = final['steps']
            if type(steps) is not int or steps < 1:
                raise ValueError('No recorded steps')
            if any(not (episode / f'step-{i:06d}.npz').is_file() for i in (0, steps-1)):
                raise ValueError('Episode frame files are unavailable')
            sha = file_hash(marker)
            reviewed = audit_rows.get(eid)
            if reviewed and (not reviewed['eligible'] or reviewed['commit_sha256'] != sha):
                raise ValueError('Online audit excludes episode or commit changed')
            entries[eid] = dict(episode_id=eid, run=str(run), steps=steps, mode=mode,
                                outcome=final['outcome'], commit_sha256=sha,
                                marker=str(marker), raw_steps_sha256=m['raw_steps_sha256'],
                                verification='full_audit' if reviewed else 'committed_basic_checks',
                                previous_split=previous_roles.get(eid),
                                image_keys=sorted(session['contract']['images']),
                                data_version=session['contract'].get('data_version'))
        except (KeyError, ValueError, OSError) as exc:
            excluded.append(dict(episode_id=marker.stem, reason=str(exc)))
    return entries, excluded


class AnnotationStore:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)

    def read(self, entry):
        path = self.output / (entry['episode_id'] + '.json')
        if not path.exists():
            return None, None, None
        raw = path.read_bytes()
        revision = hashlib.sha256(raw).hexdigest()
        try:
            annotation = json.loads(raw)
            if (annotation['episode_id'] != entry['episode_id']
                    or annotation['commit_sha256'] != entry['commit_sha256']):
                raise ValueError('标注绑定的数据已变化，请核对后再使用')
            validate_ranges(annotation['ranges'], entry['steps'])
            return annotation, revision, None
        except (KeyError, ValueError) as exc:
            return None, revision, str(exc)

    def save(self, entry, ranges, *, revision, complete=False, no_insertions=False):
        validate_ranges(ranges, entry['steps'])
        if not complete:
            raise ValueError('请确认已标出本回合全部插入成功区间')
        if no_insertions and ranges:
            raise ValueError('整回合未插入成功不能同时包含片段')
        if not ranges and not no_insertions:
            raise ValueError('请添加成功区间，或明确选择整回合未插入成功')
        old, current_revision, error = self.read(entry)
        if error:
            raise ValueError(error)
        if current_revision != revision:
            raise ValueError('标注已被另一个页面更新，请刷新后再编辑；本次未覆盖')
        path = self.output / (entry['episode_id'] + '.json')
        if old is not None:
            archive = self.output / 'history' / entry['episode_id']
            archive.mkdir(parents=True, exist_ok=True)
            backup = archive / (current_revision + '.json')
            if not backup.exists():
                backup.write_bytes(path.read_bytes())
        annotation = dict(schema='luoshi-visual-stage-labels-v1',
                          episode_id=entry['episode_id'], run=entry['run'],
                          commit_sha256=entry['commit_sha256'], ranges=ranges,
                          label_source='human_reviewed_visual_intervals',
                          outcome=entry['outcome'], source_mode=entry['mode'],
                          inserted_intervals_complete=True, no_insertions=bool(no_insertions),
                          saved_at=datetime.now(timezone.utc).isoformat())
        atomic_json(path, annotation)
        return self.read(entry)

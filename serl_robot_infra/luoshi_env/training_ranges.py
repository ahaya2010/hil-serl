"""Hash-bound training views; original replay, frame indices and labels stay intact."""
import json
from pathlib import Path

from .episodes import file_hash

SCHEMA = 'luoshi-training-starts-v1'
INTERVAL_SCHEMA = 'luoshi-training-intervals-v2'
FILENAME = 'training-ranges.json'
INTERVAL_FILENAME = 'training-intervals.json'


def load_ranges(buffers, snapshot=None, *, episode_ids=None):
    """None discovers the current view; {} explicitly preserves an untrimmed snapshot."""
    if snapshot is None:
        path = Path(buffers) / INTERVAL_FILENAME
        if not path.exists():
            path = Path(buffers) / FILENAME
        snapshot = json.loads(path.read_text()) if path.exists() else {}
    if not snapshot:
        return {}
    if snapshot.get('schema') not in (SCHEMA, INTERVAL_SCHEMA):
        raise ValueError('Unknown training range schema')
    if episode_ids is not None:
        snapshot = dict(snapshot, episodes={eid:entry for eid,entry in snapshot['episodes'].items()
                                           if eid in episode_ids})
    for eid, entry in snapshot['episodes'].items():
        if Path(eid).name != eid:
            raise ValueError('Invalid training range episode ID')
        marker = Path(buffers) / 'commits' / (eid + '.json')
        if file_hash(marker) != entry['commit_sha256']:
            raise ValueError('Training range commit changed: ' + eid)
        manifest = json.loads(marker.read_text())
        start = entry['start_step']
        stop = entry['stop_exclusive']
        legacy = snapshot['schema'] == SCHEMA
        if (type(start) is not int or type(stop) is not int
                or not 0 <= start < stop <= manifest['final']['steps']
                or manifest['final']['outcome'] != 'success'
                or (legacy and (start == 0 or stop != manifest['final']['steps'] or manifest['mode'] != 'demo'))):
            raise ValueError('Invalid successful demo training range: ' + eid)
        if not legacy:
            run = Path(manifest['episode_path']).parent
            if (run/'force_telemetry').exists() or (run/'force-telemetry-report.json').exists():
                raise ValueError('Force telemetry episode must not be trimmed: ' + eid)
            if stop < manifest['final']['steps'] and entry.get('terminal_projection') != 'confirmed_inserted_static_tail':
                raise ValueError('Tail trim requires confirmed terminal projection: ' + eid)
    return snapshot


def apply_ranges(rows, snapshot):
    """Keep contiguous views; project a verified static success tail, never edit raw rows."""
    entries = snapshot.get('episodes', {})
    result = []
    terminal = {r['infos']['episode_id']: r for r in rows if r.get('dones', False)}
    for row in rows:
        entry = entries.get(row['infos']['episode_id'])
        if entry is None:
            result.append(row)
        elif entry['start_step'] <= row['infos']['step'] < entry['stop_exclusive']:
            item = dict(row, infos=dict(row['infos'], training_start_step=entry['start_step']))
            end = terminal.get(row['infos']['episode_id'])
            if (row['infos']['step'] == entry['stop_exclusive']-1 and end is not None
                    and end['infos']['step'] >= entry['stop_exclusive']):
                if entry.get('terminal_projection') != 'confirmed_inserted_static_tail' or float(end['rewards']) != 1:
                    raise ValueError('Cannot project an unconfirmed success terminal')
                item.update(rewards=end['rewards'], dones=end['dones'], masks=end['masks'])
                item['infos'].update(training_original_terminal_step=end['infos']['step'],
                                     training_terminal_projection='confirmed_inserted_static_tail',
                                     terminated=True, truncated=False, outcome='success')
            result.append(item)
    return result


def apply_buffers(data, snapshot):
    return {key: apply_ranges(rows, snapshot) for key, rows in data.items()}


def apply_label_ranges(episode_id, intervals, snapshot):
    """Clip classifier labels after complement generation, in original step coordinates."""
    entry = snapshot.get('episodes', {}).get(episode_id)
    if entry is None:
        return intervals
    start = entry['start_step']
    if any(r['label'] == 'inserted' and r['start'] < start for r in intervals):
        raise ValueError('Training trim conflicts with inserted label: ' + episode_id)
    stop = entry['stop_exclusive']
    result = [dict(r, start=max(start, r['start']), end=min(stop,r['end']))
              for r in intervals if r['end'] > start and r['start'] < stop]
    if not result:
        raise ValueError('Training trim removes all classifier labels: ' + episode_id)
    return result

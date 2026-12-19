"""Classify newly committed collector episodes on the learner, without robot IO.

A completed episode is the publication unit. Raw y/f labels are immutable;
visual rewards and insertion prefixes exist only in this training view.
"""
import json
from pathlib import Path
import threading

import numpy as np

from .episodes import file_hash, verify_episode_commit
from .insertion_task import project_prefix
from .model_inputs import actionable_records, history_records
from .training_ranges import load_ranges, apply_ranges
from .visual_reward import insertion_reward_trace
from usb_insertion.recording import atomic_json, read_steps


class VisualReplayLoader:
    def __init__(self, buffers, output, model, acceptance, history, keys, ranges=None):
        self.buffers, self.output = Path(buffers), Path(output)
        self.model, self.acceptance, self.history, self.keys = model, acceptance, history, keys
        self.ranges = ranges
        self.output.mkdir(parents=True, exist_ok=True)

    def __call__(self, entry):
        eid = entry['episode_id']
        marker = self.buffers/'commits'/(eid+'.json')
        if file_hash(marker) != entry['commit_sha256']:
            raise ValueError('Incoming commit changed')
        commit = json.loads(marker.read_text())
        directory = Path(commit['episode_path'])
        session = json.loads((directory/'session.json').read_text())
        report = json.loads((directory.parent/'report.json').read_text())
        if (session.get('purpose') == 'reset' or session.get('task_objective') != 'insertion_only'
                or session['backend'] != 'live' or session['mode'] not in ('demo','online')
                or session['contract'] != self.model.task or report['status'] != 'passed'
                or commit['final']['outcome'] not in ('success','failure')):
            raise ValueError('Require a completed live insertion task with matching cameras')
        # Successful demos alone enter the expert pool. Failed online remains valuable.
        if session['mode'] == 'demo' and commit['final']['outcome'] != 'success':
            raise ValueError('Failed demo excluded from expert pool')
        _, data = verify_episode_commit(directory, self.buffers)
        rows = data['buffer']
        observations = [rows[0]['observations']] + [r['next_observations'] for r in rows]
        probabilities = []
        for offset in range(0,len(observations),32):
            chunk = observations[offset:offset+32]
            padded = chunk + [chunk[-1]]*(32-len(chunk))
            probabilities.extend(float(x) for x in self.model.probabilities(
                {k:np.stack([o[k] for o in padded]) for k in self.model.keys})[:len(chunk)])
        if probabilities[0] > .85:
            raise ValueError('Already inserted or visual false positive at initial observation')
        trace = insertion_reward_trace(probabilities[1:])
        if trace is None and commit['final']['outcome'] == 'success':
            raise ValueError('Known success without visual insertion; inspect classification')
        prefix = dict(eligible=True, stop_exclusive=trace['stop_exclusive'] if trace else len(rows),
                      outcome='success' if trace else 'failure',
                      reward_source=('operator_accepted_visual_insertion' if self.acceptance['status']=='operator_accepted'
                                     else 'validated_visual_insertion'))
        for _, metadata in read_steps(directory, array_keys=()):
            if metadata['command'].get('retreat') and metadata['command']['sequence'] < prefix['stop_exclusive']:
                raise ValueError('Preset reset inside task prefix')
        ranges = (load_ranges(self.buffers,self.ranges,episode_ids={eid})
                  if commit['final']['outcome'] == 'success' else {})
        result = actionable_records(history_records(apply_ranges(project_prefix(rows,prefix),ranges),self.history,self.keys))
        if not result or file_hash(marker) != entry['commit_sha256']:
            raise ValueError('Empty prefix or source changed while loading')
        result = [dict(row,infos=dict(row['infos'],collection_mode=session['mode'])) for row in result]
        atomic_json(self.output/(eid+'.json'),dict(**entry,prefix=prefix,raw_outcome=commit['final']['outcome'],
            classifier_sha256=self.model.info['checkpoint_sha256'],reward_validation_status=self.acceptance['status'],
            probabilities=probabilities,training_ranges=ranges.get('episodes',{}).get(eid),raw_modified=False))
        return result


class CommitWatcher:
    """Only final commit markers, never open episodes; held-out IDs stay protected."""
    def __init__(self, buffers, service, seen=(), interval=2.):
        self.buffers, self.service = Path(buffers), service
        self.seen = set(seen)
        self.interval = interval
        self.stop = threading.Event()

    def scan(self):
        for marker in sorted((self.buffers/'commits').glob('*.json')):
            eid = marker.stem
            if eid in self.seen:
                continue
            # report.json is written after commit; wait until it exists.
            try:
                commit = json.loads(marker.read_text())
                if not (Path(commit['episode_path']).parent/'report.json').is_file():
                    continue
                response = self.service.request('send-stats', dict(identity=self.service.identity,
                    operation='commit',entry=dict(episode_id=eid,commit_sha256=file_hash(marker))))
                if response.get('success'):
                    self.seen.add(eid)
            except (OSError,ValueError,KeyError):
                continue

    def __enter__(self):
        def run():
            while not self.stop.is_set():
                self.scan()
                self.stop.wait(self.interval)
        self.thread = threading.Thread(target=run,name='committed-replay-watcher',daemon=True)
        self.thread.start()
        return self

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join(5)

"""Import ordered training/assessment events without restarting Learners.

Snapshots can arrive late or be corrected. Rebuild only their affected run,
then ask the serving process to reload its cache; never append an older snapshot
behind newer steps. Training-only polls still append incrementally.
"""
import json
import math
from pathlib import Path
import tempfile
import time

from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter


def scalars(value, prefix=''):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from scalars(item, f'{prefix}/{key}' if prefix else key)
    elif isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value):
        yield prefix, float(value)


def event_step(row, fallback=0, *, checkpoint=False):
    """Use actual counters, never planned training budgets as current steps."""
    for counts in (row, row.get('update_counts', {})):
        for key in ('learner_steps', 'learner_step'):
            if counts.get(key) is not None:
                return int(counts[key])
    step = int(row.get('step', row.get('update', fallback)))
    if checkpoint:
        config = row.get('update_schedule') or row.get('training_config', {})
        if 'cta_ratio' in config:
            step = (step - int(config.get('initial_critic_updates', 0))) // int(config['cta_ratio'])
    return step


class LogBridge:
    def __init__(self, source, output):
        self.source, self.output = Path(source).resolve(), Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.cursor_path = self.output / 'cursors.json'
        self.cursors = json.loads(self.cursor_path.read_text()) if self.cursor_path.exists() else {}
        self.writers = {}

    def write(self, run, step, values, prefix):
        name = str(run.relative_to(self.source)) or 'training'
        if name not in self.writers:
            self.writers[name] = EventFileWriter(str(self.output / name), flush_secs=5)
        self.writers[name].add_event(self.event(step, values, prefix))

    @staticmethod
    def event(step, values, prefix):
        summary = Summary(value=[Summary.Value(tag=key, simple_value=value)
                                 for key, value in scalars(values, prefix)])
        return Event(wall_time=time.time(), step=int(step), summary=summary)

    def training_rows(self, path, offset=0):
        if path.stat().st_size < offset:
            raise ValueError('Training log was truncated: ' + str(path))
        with path.open('rb') as stream:
            stream.seek(offset)
            while line := stream.readline():
                if not line.endswith(b'\n'):
                    break
                row = json.loads(line)
                yield event_step(row), row.get('metrics', row), 'train'
                self.cursors[str(path)] = stream.tell()

    def snapshots(self, run):
        for metadata in sorted(run.glob('checkpoints/step_*/metadata.json')):
            row = json.loads(metadata.read_text())
            step = event_step(row, int(metadata.parent.name[5:]), checkpoint=True)
            yield step, row.get('validation', {}), 'validation'
            self.cursors[str(metadata)] = metadata.stat().st_mtime_ns
            report = run / 'framewise' / metadata.parent.name / 'report.json'
            if report.exists():
                yield step, json.loads(report.read_text()).get('metrics', {}), 'my_metrics'
                self.cursors[str(report)] = report.stat().st_mtime_ns

    def rebuild(self, run):
        name = str(run.relative_to(self.source))
        if name in self.writers:
            self.writers.pop(name).close()
        destination = self.output / name
        destination.mkdir(parents=True, exist_ok=True)
        old_files = list(destination.glob('events.out.tfevents.*'))
        rows = list(self.snapshots(run))
        log = run / 'metrics.jsonl'
        if log.exists():
            rows.extend(self.training_rows(log))
        # Deduplicate a repeated logged step/tag, retaining its latest value.
        points = {}
        for step, values, prefix in rows:
            for tag, value in scalars(values, prefix):
                points[(step, tag)] = value
        by_step = {}
        for (step, tag), value in sorted(points.items()):
            by_step.setdefault(step, {})[tag] = value
        with tempfile.TemporaryDirectory(prefix='.luoshi-tb-', dir=self.output.parent) as temporary:
            writer = EventFileWriter(temporary)
            for step, values in by_step.items():
                writer.add_event(self.event(step, values, ''))
            writer.close()
            event_file = next(Path(temporary).glob('events.out.tfevents.*'))
            event_file.replace(destination / event_file.name)
        for path in old_files:
            path.unlink()
        return bool(old_files)

    def poll(self):
        rebuilds = set()
        for pattern in ('checkpoints/step_*/metadata.json', 'framewise/step_*/report.json'):
            for path in self.source.rglob(pattern):
                if self.cursors.get(str(path)) != path.stat().st_mtime_ns:
                    run = path.parents[2]
                    if (run / 'checkpoints' / path.parent.name / 'metadata.json').exists():
                        rebuilds.add(run)
        reload_required = False
        for run in sorted(rebuilds):
            reload_required |= self.rebuild(run)
        for path in sorted(self.source.rglob('metrics.jsonl')):
            if path.parent not in rebuilds:
                for step, values, prefix in self.training_rows(path, self.cursors.get(str(path), 0)):
                    self.write(path.parent, step, values, prefix)
        for writer in self.writers.values():
            writer.flush()
        temporary = self.cursor_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.cursors, indent=2))
        temporary.replace(self.cursor_path)
        return reload_required

    def close(self):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()

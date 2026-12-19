"""Crash-resilient recording with explicit command acceptance and timing audit."""

import json
import os
from pathlib import Path
import uuid

import numpy as np


def atomic_json(path, value):
    path = Path(path)
    # A killed writer may leave a partial temporary file. Each new attempt uses
    # its own name; readers still see only the final atomically replaced path.
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    with temporary.open('x') as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _sync_directory(path.parent)


def _sync_directory(path):
    descriptor = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class EpisodeWriter:
    """Use from a writer worker, never inside a servo/control callback.

    Each committed step is a standalone NPZ (no pickle, no object arrays).
    Missing episode.json means interrupted; existing output is never overwritten.
    The caller must keep any queue bounded and stop acquisition on writer failure.
    """

    def __init__(self, directory, session, *, defer_sync=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.count = 0
        self.closed = False
        self.defer_sync = defer_sync
        atomic_json(self.directory / 'session.json', {
            **session, 'schema': session.get('schema', 'fr3-usb-acquisition-v1'), 'policy_hz': 20,
            'exposure_synchronized': False})

    def append(self, arrays, metadata):
        if self.closed:
            raise RuntimeError('Episode already closed')
        if 'timing' not in metadata or 'command' not in metadata:
            raise ValueError('Every step needs timing and command provenance')
        command = metadata['command']
        if command.get('accepted', False) and (
                command.get('accepted_sequence') is None
                or command.get('sent_monotonic_ns') is None):
            raise ValueError('Accepted command requires backend sequence and send time')
        values = {key: np.asarray(value) for key, value in arrays.items()}
        if 'metadata_json' in values or any(v.dtype.hasobject for v in values.values()):
            raise ValueError('Reserved key or object array in recording')
        values['metadata_json'] = np.asarray(json.dumps(metadata, allow_nan=False))
        target = self.directory / f'step-{self.count:06d}.npz'
        temporary = target.with_suffix('.tmp')
        with temporary.open('xb') as stream:
            # Raw lossless arrays avoid zlib stalling the writer at camera rate.
            np.savez(stream, **values)
            stream.flush()
            if not self.defer_sync:
                os.fsync(stream.fileno())
        temporary.replace(target)
        if not self.defer_sync:
            _sync_directory(self.directory)
        self.count += 1

    def finish(self, outcome, reason):
        if self.closed or outcome not in ('success', 'failure', 'aborted', 'unlabelled'):
            raise ValueError('Invalid or repeated episode completion')
        if self.defer_sync:
            # Publish the final marker only after every complete step is durable.
            for index in range(self.count):
                with (self.directory / f'step-{index:06d}.npz').open('rb') as stream:
                    os.fsync(stream.fileno())
            _sync_directory(self.directory)
        atomic_json(self.directory / 'episode.json', dict(
            steps=self.count, outcome=outcome, reason=reason))
        self.closed = True


def read_steps(directory, array_keys=None):
    """Recover fully committed steps, also from interrupted episodes."""
    selected = None if array_keys is None else frozenset(array_keys)
    for index, path in enumerate(sorted(Path(directory).glob('step-*.npz'))):
        if path.name != f'step-{index:06d}.npz':
            raise ValueError('Gap in committed episode steps')
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata_json']))
            arrays = {key: data[key].copy() for key in data.files
                      if key != 'metadata_json' and (selected is None or key in selected)}
        yield arrays, metadata

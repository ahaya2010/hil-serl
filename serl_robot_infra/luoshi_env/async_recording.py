"""Bounded disk process shared by all episodes in a continuous collection.

Only the disk process publishes replay commits. Capture completion is explicitly
separate from durable completion; compression/upload run after durable export.
"""
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty, Queue
import signal
from threading import Thread
import time
from types import SimpleNamespace

import numpy as np

from usb_insertion.recording import EpisodeWriter, atomic_json, _sync_directory


def send(queue, failure, root, kind, **data):
    if failure.is_set():
        raise RuntimeError('Background disk writer failed; see persistence.json / writer-error.json')
    queue.put_nowait(dict(root=str(root), kind=kind, **data))


class AsyncJournal:
    def __init__(self, directory, session, queue, failure):
        self.root = Path(directory).parent
        self.queue, self.failure = queue, failure
        send(queue, failure, self.root, 'journal_open', session=session)

    def append(self, obs, action, next_obs, meta):
        arrays = {**{'obs_' + k: v for k, v in obs.items()},
                  **{'next_' + k: v for k, v in next_obs.items()}, 'action': action}
        send(self.queue, self.failure, self.root, 'step',
             arrays=copy.deepcopy(arrays), meta=copy.deepcopy(meta))

    def finish(self, outcome, reason):
        send(self.queue, self.failure, self.root, 'journal_end', outcome=outcome, reason=reason)


def disk_process(queue, failure, log_root):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    parent_pid = os.getppid()
    states = {}
    finalizations = Queue(maxsize=4)

    def finalize():
        while True:
            item = finalizations.get()
            if item is None:
                return
            root, state = item
            report = state['final']['report']
            started = time.monotonic()
            timings = dict(queue_wait_s=started - state['final']['submitted_monotonic'])
            try:
                for name, stream in state.get('streams', {}).items():
                    stream.close()
                    directory = root / name
                    for path in directory.glob('frame-*.npz'):
                        with path.open('rb') as file:
                            os.fsync(file.fileno())
                    with (directory / 'frames.jsonl').open('rb') as file:
                        os.fsync(file.fileno())
                    _sync_directory(directory)
                    summary = state['camera_end'][name]
                    if state['frames'][name] != summary['frames']:
                        raise RuntimeError('Camera frame count differs: ' + name)
                    atomic_json(directory / 'summary.json', dict(summary, durable=True,
                        status='passed', storage_sync='on_close', publication='memory_before_disk'))
                if 'journal' in state:
                    state['journal'].finish(**state['journal_end'])
                timings['sync_s'] = time.monotonic() - started
                export_started = time.monotonic()
                if 'journal' in state and report['purpose'] == 'task':
                    from .episodes import export_episode, buffer_counts
                    buffers = state['final']['buffers'] or str(root / 'replay')
                    export_episode(root / 'episode', buffers)
                    report.update(export_committed=True, buffer_counts=buffer_counts(buffers))
                timings['export_s'] = time.monotonic() - export_started
                report['persistence_status'] = 'durable'
                atomic_json(root / 'report.json', report)
                compression_started = time.monotonic()
                if state['final']['compress'] and report['status'] == 'passed':
                    from .storage import compress_run
                    compress_run(root)
                timings['compression_s'] = time.monotonic() - compression_started
                timings['total_finalize_s'] = time.monotonic() - started
                # Reset summary is written by the controller before authorizing
                # upload. Do not mutate the episode after uploading starts.
                atomic_json(root / 'persistence.json', dict(status='passed', writer_pid=os.getpid(),
                    export_committed=report['export_committed'], timings=timings))
                from .episode_upload import maybe_enqueue
                maybe_enqueue(SimpleNamespace(output=root, purpose=report['purpose'],
                                               **state['final']['upload']))
                print(f'后台落盘完成：{root.name}', flush=True)
            except BaseException as exc:
                failure.set()
                atomic_json(root / 'persistence.json', dict(status='failed', error=repr(exc)))
            finally:
                finalizations.task_done()

    thread = Thread(target=finalize, name='episode-finalizer', daemon=True)
    thread.start()
    try:
        while True:
            try:
                message = queue.get(timeout=1)
            except Empty:
                if os.getppid() != parent_pid:
                    raise RuntimeError('Collector exited without a disk handoff; partial files retained')
                continue
            if message is None:
                break
            root = Path(message.pop('root'))
            kind = message.pop('kind')
            state = states.setdefault(root, dict(camera_end={}, robot_end=set(), streams={}, frames={}))
            if kind == 'journal_open':
                state['journal'] = EpisodeWriter(root / 'episode', message['session'], defer_sync=True)
            elif kind == 'step':
                state['journal'].append(message['arrays'], message['meta'])
            elif kind == 'journal_end':
                state['journal_end'] = message
            elif kind == 'frame':
                name, meta, arrays = message['name'], message['meta'], message['arrays']
                directory = root / name
                if name not in state['streams']:
                    directory.mkdir(parents=True, exist_ok=True)
                    state['streams'][name] = (directory / 'frames.jsonl').open('x')
                    state['frames'][name] = 0
                if meta['saved_index'] != state['frames'][name]:
                    raise RuntimeError('Noncontiguous asynchronous camera frames')
                path = root / meta['file']
                with path.with_suffix('.tmp').open('xb') as file:
                    np.savez(file, **arrays, metadata_json=np.asarray(json.dumps(meta)))
                path.with_suffix('.tmp').replace(path)
                state['streams'][name].write(json.dumps(meta) + '\n')
                state['frames'][name] += 1
            elif kind == 'camera_end':
                state['camera_end'][message['name']] = message['summary']
            elif kind == 'json':
                path = root / message['path']
                path.parent.mkdir(parents=True, exist_ok=True)
                atomic_json(path, message['value'])
            elif kind == 'robot_end':
                state['robot_end'].add(message['name'])
            elif kind == 'final':
                message.setdefault('submitted_monotonic', time.monotonic())
                state['final'] = message
            else:
                raise ValueError('Unknown disk message: ' + kind)
            final = state.get('final')
            if (final and set(final['cameras']) <= set(state['camera_end'])
                    and set(final['robots']) <= state['robot_end']
                    and ('journal' not in state or 'journal_end' in state)):
                finalizations.put((root, states.pop(root)))
        finalizations.join()
        if states:
            raise RuntimeError('Incomplete disk handoffs: ' + ', '.join(map(str, states)))
    except BaseException as exc:
        failure.set()
        atomic_json(Path(log_root) / 'writer-error.json', dict(error=repr(exc), pending=list(map(str, states))))
    finally:
        finalizations.put(None)
        thread.join()


class DiskWriter:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        context = mp.get_context('spawn')
        self.queue, self.failure = context.Queue(96), context.Event()
        self.process = context.Process(target=disk_process, args=(self.queue, self.failure, self.root))
        self.process.start()

    def check(self):
        if self.failure.is_set() or not self.process.is_alive():
            raise RuntimeError('Background disk writer failed: ' + str(self.root / 'writer-error.json'))

    def finalize(self, args, report, cameras, robots):
        self.check()
        send(self.queue, self.failure, args.output, 'final', report=copy.deepcopy(report),
             submitted_monotonic=time.monotonic(),
             cameras=list(cameras), robots=list(robots), buffers=str(args.buffers) if args.buffers else None,
             compress=bool(getattr(args, 'compress_raw', False)),
             await_reset=bool(getattr(args, 'reset_after_trial', False)),
             upload={key: getattr(args, key, None) for key in ('upload_success', 'upload_host', 'upload_root')})

    def close(self):
        if self.process.is_alive():
            self.queue.put(None, timeout=10)
            self.process.join(timeout=300)
        if self.process.is_alive():
            raise RuntimeError('Disk writer still draining; PID ' + str(self.process.pid))
        if self.failure.is_set():
            self.queue.cancel_join_thread()
        self.queue.close()
        if self.failure.is_set() or self.process.exitcode != 0:
            raise RuntimeError('Disk finalization failed; raw files retained: ' + str(self.root))

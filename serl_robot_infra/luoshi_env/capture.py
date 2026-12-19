"""Durable camera frames and causal host-receipt alignment for configured devices.

The legacy single-arm aligner remains available for historical capture tools.
Receipt-time alignment does not imply hardware exposure synchronization.
"""

from collections import deque
import json
import os
from pathlib import Path
from queue import Full, Queue
from threading import Thread
import time

import numpy as np

from usb_insertion.recording import atomic_json, _sync_directory
from .images import policy_image

SCHEMA = 'luoshi-right-camera-state-diagnostic-v1'
SOURCES = ('right_wrist', 'scene', 'robot')


class CameraStreamDiscontinuity(ValueError):
    """Source sequence/clock failure, distinct from an image write failure."""

    def __init__(self, previous, current):
        self.details = dict(previous=list(previous), current=list(current),
            receipt_gap_ms=(current[1]-previous[1])/1e6,
            frame_id_regressed=current[0] <= previous[0],
            host_time_regressed=current[1] <= previous[1],
            device_time_regressed=current[2] <= previous[2],
            clock_changed=current[3] != previous[3])
        super().__init__(f'Camera frame ID/time regressed or clock changed: '
                         f'previous={previous}, current={current}; '
                         f'receipt_gap_ms={self.details["receipt_gap_ms"]:.3f}')


class FrameSink:
    """Bounded raw writer; deferred mode publishes fresh memory images first.

    Deferred sessions must verify the durable close summary before replay export.
    Legacy mode retains publication only after an atomically saved frame.
    """

    def __init__(self, root, source, channel, capacity=None, device_frame_ids=None, image_transform=None,
                 defer_sync=False, recording_event=None, recording_cutoff=None, operator_preview=None, disk_queue=None, disk_failure=None):
        self.root, self.source, self.channel = Path(root), source, channel
        self.image_transform = image_transform
        self.defer_sync = defer_sync
        self.disk_queue, self.disk_failure = disk_queue, disk_failure
        if recording_event is not None and not defer_sync:
            raise ValueError('Preview gating requires deferred publication')
        self.recording_event = recording_event
        self.recording_cutoff = recording_cutoff
        self.operator_preview = operator_preview
        self.pre_roll = deque(maxlen=6)
        self.preview_frames = 0
        self.durable = False
        self.final_sync_ms = None
        self.timing_max_ms = {}
        self.device_frame_ids = source == 'right_wrist' if device_frame_ids is None else device_frame_ids
        self.root.mkdir(parents=True, exist_ok=False)
        self.queue = Queue(maxsize=capacity if capacity is not None else (64 if defer_sync else 16))
        self.error, self.count, self.peak = None, 0, 0
        self.submitted = self.published = 0
        self.previous = None
        self.thread = Thread(target=self._run, name=source + '-writer', daemon=True)
        if disk_queue is None:
            self.thread.start()

    def append(self, sample):
        self.check()
        # A terminal event closes acquisition, not the writer queue: already
        # accepted frames must still reach durable storage.
        if (self.recording_cutoff is not None and self.recording_cutoff.value
                and sample.received_ns > self.recording_cutoff.value):
            return
        try:
            if self.defer_sync:
                arrays, meta = self._prepare(sample, self.submitted)
                if self.recording_event is not None and not self.recording_event.is_set():
                    self.pre_roll.append((arrays, meta))
                    self.preview_frames += 1
                    preview = dict(meta, preview_only=True,
                        file=str(Path(self.source)/f'preview-{self.preview_frames:09d}.npz'),
                        host_available_monotonic_ns=time.monotonic_ns())
                    self._publish(arrays, preview, preview=True)
                    return
                while self.pre_roll:
                    self._submit(*self.pre_roll.popleft())
                self._submit(arrays, meta)
            else:
                self.queue.put_nowait(sample)
            self.peak = max(self.peak, self.queue.qsize())
        except Full:
            self.error = RuntimeError('Camera writer/publication queue full; frame loss is not silent')
            raise self.error from None
        except BaseException as exc:
            self.error = exc
            raise

    def _prepare(self, sample, index):
        current = (sample.sequence, sample.received_ns, sample.device_time, sample.device_clock)
        if self.previous is not None and (current[0] <= self.previous[0]
                or current[1] <= self.previous[1] or current[2] <= self.previous[2]
                or current[3] != self.previous[3]):
            raise CameraStreamDiscontinuity(self.previous, current)
        missing = 0 if self.previous is None else current[0]-self.previous[0]-1
        interval_ms = None if self.previous is None else current[2]-self.previous[2]
        if interval_ms is not None and sample.device_clock == 'zed_image_ns':
            interval_ms /= 1e6
        self.previous = current
        arrays = {key: sample.data[key] for key in ('rgb', 'depth_raw') if key in sample.data}
        rgb = arrays['rgb']
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('Expected RGB uint8 image')
        if 'depth_raw' in arrays and (arrays['depth_raw'].shape != rgb.shape[:2]
                                     or arrays['depth_raw'].dtype != np.uint16):
            raise ValueError('Depth must be aligned uint16 with the RGB dimensions')
        # Deferred publication allows the producer to advance before saving.
        # Own raw pixels even if an SDK/producer reuses its next frame's buffer.
        if self.defer_sync:
            arrays = {key: value.copy() for key, value in arrays.items()}
            rgb = arrays['rgb']
        meta = dict(sample.metadata(), source=self.source, saved_index=index,
                    sequence_kind='device_frame_id' if self.device_frame_ids else 'software_counter',
                    missing_device_frame_ids=missing if self.device_frame_ids else None,
                    missing_source_sequence_ids=missing, device_frame_interval_ms=interval_ms,
                    camera_extra={k: v for k, v in sample.data.items() if k not in arrays})
        if self.image_transform is not None:
            arrays['policy_rgb'] = policy_image(rgb, self.image_transform)
            meta['image_preprocess'] = self.image_transform
        if self.operator_preview is not None:
            try:
                self.operator_preview.publish(rgb, sample.received_ns)
            except Exception:
                # Optional display failures must not invalidate acquisition.
                self.operator_preview = None
        return arrays, meta

    def _submit(self, arrays, meta):
        meta = dict(meta, saved_index=self.submitted,
                    file=str(Path(self.source)/f'frame-{self.submitted:06d}.npz'),
                    host_available_monotonic_ns=time.monotonic_ns())
        if self.disk_queue is None:
            self.queue.put_nowait((arrays, dict(meta)))
        else:
            from .async_recording import send
            send(self.disk_queue, self.disk_failure, self.root.parent, 'frame',
                 name=self.source, arrays=arrays, meta=dict(meta))
        self.submitted += 1
        self._publish(arrays, meta)

    def _publish(self, arrays, meta, preview=False):
        event = dict(kind='camera', source=self.source, payload=meta)
        if self.image_transform is not None:
            event['policy_rgb'] = arrays['policy_rgb']
        self.channel.put_nowait(event)
        if not preview:
            self.published += 1

    def check(self):
        if self.disk_failure is not None and self.disk_failure.is_set():
            raise RuntimeError('Background disk writer failed')
        if self.error:
            if isinstance(self.error, CameraStreamDiscontinuity):
                raise RuntimeError(f'{self.source} camera stream discontinuity: {self.error}') from self.error
            raise RuntimeError(f'{self.source} camera writer failed: '
                               f'{type(self.error).__name__}: {self.error}') from self.error

    def _run(self):
        phase, current = 'open_index', None
        try:
            with (self.root / 'frames.jsonl').open('x') as log:
                while True:
                    sample = self.queue.get()
                    if sample is None:
                        break
                    phase = 'validate_frame'
                    if self.defer_sync:
                        arrays, meta = sample
                        current = (meta['sequence'], meta['host_received_monotonic_ns'],
                                   meta['device_time'], meta['device_clock'])
                    else:
                        current = (sample.sequence, sample.received_ns, sample.device_time, sample.device_clock)
                        arrays, meta = self._prepare(sample, self.count)
                    name = f'frame-{self.count:06d}.npz'
                    path = self.root / name
                    temporary = path.with_suffix('.tmp')
                    phase = 'write_frame'
                    write_started = time.monotonic_ns()
                    with temporary.open('xb') as stream:
                        np.savez(stream, **arrays, metadata_json=np.array(json.dumps(meta, allow_nan=False)))
                        stream.flush()
                        if not self.defer_sync:
                            os.fsync(stream.fileno())
                    temporary.replace(path)
                    if not self.defer_sync:
                        _sync_directory(self.root)
                    write_ended = time.monotonic_ns()
                    if not self.defer_sync:
                        meta.update(file=str(Path(self.source) / name), host_available_monotonic_ns=write_ended)
                    received = meta['host_received_monotonic_ns']
                    ready = meta['camera_extra'].get('acquisition_timing', {}).get('ready_monotonic_ns', received)
                    meta['writer_timing_ms'] = dict(
                        ready_to_write=(write_started-ready)/1e6,
                        write_and_replace=(write_ended-write_started)/1e6,
                        receipt_to_available=(meta['host_available_monotonic_ns']-received)/1e6,
                        receipt_to_saved=(write_ended-received)/1e6)
                    for key, value in meta['writer_timing_ms'].items():
                        self.timing_max_ms[key] = max(value, self.timing_max_ms.get(key, 0.))
                    phase = 'publish_frame'
                    log.write(json.dumps(meta, allow_nan=False) + '\n')
                    log.flush()
                    if not self.defer_sync:
                        self._publish(arrays, meta)
                    self.count += 1
                phase = 'final_sync'
                sync_started = time.monotonic_ns()
                if self.defer_sync:
                    for index in range(self.count):
                        with (self.root / f'frame-{index:06d}.npz').open('rb') as stream:
                            os.fsync(stream.fileno())
                os.fsync(log.fileno())
                _sync_directory(self.root)
                self.final_sync_ms = (time.monotonic_ns()-sync_started)/1e6
                self.durable = True
        except BaseException as exc:
            self.error = exc
            try:
                atomic_json(self.root/'writer-error.json', dict(
                    phase=phase, error_type=type(exc).__name__, error=str(exc),
                    failure_kind='camera_stream_discontinuity' if isinstance(exc, CameraStreamDiscontinuity) else 'camera_writer_failure',
                    stream_diagnostics=getattr(exc, 'details', None),
                    previous=self.previous, current=current, published_frames=self.published,
                    saved_frames=self.count,
                    monotonic_ns=time.monotonic_ns()))
            except Exception:
                pass  # A broken disk must not replace the original failure.

    def close(self):
        if self.disk_queue is not None:
            self.check()
            from .async_recording import send
            send(self.disk_queue, self.disk_failure, self.root.parent, 'camera_end', name=self.source,
                 summary=dict(frames=self.submitted, published_frames=self.published,
                     preview_frames_not_streamed_to_disk=self.preview_frames,
                     pre_roll_capacity=6, storage_sync='on_close'))
            return
        if self.thread.is_alive():
            try:
                self.queue.put(None, timeout=2)
            except Full:
                raise RuntimeError('Camera writer could not drain during shutdown') from None
            # Large runs may need several seconds of durable writes after the
            # control loop has stopped. This budget never delays active frames.
            self.thread.join(timeout=60 if self.defer_sync else 8)
        if self.thread.is_alive():
            raise RuntimeError('Camera writer did not stop')
        self.check()
        if self.published != self.count or (self.defer_sync and self.submitted != self.count):
            raise RuntimeError('Camera published/saved frame counts differ')
        atomic_json(self.root / 'summary.json', dict(status='passed', frames=self.count,
                    sampled_queue_peak=self.peak, queue_capacity=self.queue.maxsize,
                    storage_sync='on_close' if self.defer_sync else 'per_frame',
                    durable=self.durable, final_sync_ms=self.final_sync_ms,
                    publication='memory_before_disk' if self.defer_sync else 'after_atomic_save',
                    published_frames=self.published,
                    preview_frames_not_streamed_to_disk=self.preview_frames,
                    pre_roll_capacity=self.pre_roll.maxlen if self.recording_event is not None else 0,
                    writer_timing_max_ms=self.timing_max_ms))


class ReceiptAligner:
    def __init__(self, capacity=512, state_age_ms=50., camera_age_ms=100., camera_skew_ms=50.):
        self.history = {key: deque(maxlen=capacity) for key in SOURCES}
        self.state_age_ms, self.camera_age_ms, self.camera_skew_ms = state_age_ms, camera_age_ms, camera_skew_ms

    def append(self, source, payload, parent_received_ns):
        if source not in self.history:
            raise ValueError('Unknown capture source')
        row = dict(payload, parent_received_monotonic_ns=parent_received_ns)
        previous = self.history[source][-1] if self.history[source] else None
        if previous and row['host_received_monotonic_ns'] <= previous['host_received_monotonic_ns']:
            raise ValueError('Repeated or backward source time')
        self.history[source].append(row)

    def select(self, cutoff_ns):
        chosen = {}
        for source, rows in self.history.items():
            candidates = [r for r in rows if max(r['host_received_monotonic_ns'],
                r.get('host_available_monotonic_ns', 0), r['parent_received_monotonic_ns']) <= cutoff_ns]
            if not candidates:
                raise ValueError('No causally available sample: ' + source)
            row = candidates[-1]
            age_ms = (cutoff_ns - row['host_received_monotonic_ns']) / 1e6
            maximum = self.state_age_ms if source == 'robot' else self.camera_age_ms
            if age_ms > maximum:
                raise ValueError(f'Stale {source}: {age_ms:.1f} ms > {maximum:.1f} ms')
            chosen[source] = dict(row, age_ms=age_ms)
        skew = abs(chosen['right_wrist']['host_received_monotonic_ns'] -
                   chosen['scene']['host_received_monotonic_ns']) / 1e6
        if skew > self.camera_skew_ms:
            raise ValueError(f'Camera receipt skew {skew:.1f} ms > {self.camera_skew_ms:.1f} ms')
        return dict(cutoff_monotonic_ns=cutoff_ns, camera_receipt_skew_ms=skew,
                    robot=chosen['robot'], cameras={k: chosen[k] for k in ('right_wrist', 'scene')})


class TimelineAligner:
    """Pair fresh causal camera frames around their newest common receipt time."""

    def __init__(self, arms, cameras, capacity=512):
        self.arms, self.cameras = tuple(arms), tuple(cameras)
        self.history = {k: deque(maxlen=capacity) for k in (*('robot:'+a for a in arms), *cameras)}

    append = ReceiptAligner.append

    def select(self, cutoff_ns):
        chosen, camera_history = {}, {}
        for source, rows in self.history.items():
            available = [r for r in rows if max(r['host_received_monotonic_ns'],
                r['host_available_monotonic_ns'], r['parent_received_monotonic_ns']) <= cutoff_ns]
            if not available:
                raise ValueError('No causally available sample: '+source)
            row = available[-1]
            age = (cutoff_ns-row['host_received_monotonic_ns'])/1e6
            if age > (50 if source.startswith('robot:') else 100):
                raise ValueError(f'Stale {source}: {age:.1f} ms')
            if source.startswith('robot:'):
                chosen[source] = dict(row, age_ms=age)
            else:
                camera_history[source] = [r for r in available
                    if cutoff_ns-r['host_received_monotonic_ns'] <= 100_000_000]
        # Independent cameras need not deliver their latest frame together.
        # Match against the newest time reached by every camera, using only
        # delivered, fresh frames (memory publication in async sessions). Do not
        # wait for disk persistence in the control loop.
        anchor = min(rows[-1]['host_received_monotonic_ns'] for rows in camera_history.values())
        for source, rows in camera_history.items():
            row = min(rows, key=lambda r:(abs(r['host_received_monotonic_ns']-anchor),
                                          -r['host_received_monotonic_ns']))
            chosen[source] = dict(row,age_ms=(cutoff_ns-row['host_received_monotonic_ns'])/1e6)
        camera_times = [chosen[c]['host_received_monotonic_ns'] for c in self.cameras]
        skew = (max(camera_times)-min(camera_times))/1e6
        if skew > 50:
            raise ValueError(f'Camera receipt skew {skew:.1f} ms > 50 ms')
        return dict(cutoff_monotonic_ns=cutoff_ns, camera_receipt_skew_ms=skew,
                    robots={a:chosen['robot:'+a] for a in self.arms},
                    cameras={c:chosen[c] for c in self.cameras})

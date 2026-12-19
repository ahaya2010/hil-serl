"""Recorded RGB-D frames and diagnostic pairing; no robot or camera imports.

Host receipt times are useful for finding candidate image pairs. They are not
exposure times and must not be used to certify moving-camera geometry.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    source: str
    index: int
    received_ns: int
    device_timestamp: float
    device_clock: str
    rgb: np.ndarray
    depth_m: np.ndarray | None = None

    def __post_init__(self):
        if self.source not in ('d405', 'zed') or self.index < 0:
            raise ValueError('Invalid frame source/index')
        if self.received_ns <= 0 or not np.isfinite(self.device_timestamp):
            raise ValueError('Invalid frame timestamp')
        if self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[2] != 3:
            raise ValueError('RGB must be uint8 HxWx3')
        if self.depth_m is not None:
            if self.depth_m.shape != self.rgb.shape[:2] or self.depth_m.dtype != np.float32:
                raise ValueError('Depth must be aligned float32 metres')
            if np.isinf(self.depth_m).any() or np.any(self.depth_m[np.isfinite(self.depth_m)] <= 0):
                raise ValueError('Invalid depth must be NaN; valid depth must be positive')


def load_metadata(directory, source):
    if source not in ('d405', 'zed'):
        raise ValueError('Unknown source')
    directory = Path(directory).resolve()
    metadata = json.loads((directory / 'camera.json').read_text())
    samples = metadata['samples']
    if not metadata['ok'] or len(samples) != metadata['frames'] or len(samples) < 2:
        raise ValueError('Incomplete camera recording')
    fields = (('color_number', 'depth_number', 'color_timestamp_ms', 'depth_timestamp_ms')
              if source == 'd405' else ('image_timestamp_ns',))
    for field in ('host_received_monotonic_ns', *fields):
        values = [sample[field] for sample in samples]
        if any(not np.isfinite(value) or value < 0 for value in values):
            raise ValueError(f'Invalid {field}')
        if any(b <= a for a, b in zip(values, values[1:])):
            raise ValueError(f'Non-increasing {source} {field}')
    if source == 'd405':
        scale = metadata['depth_scale_m']
        if not np.isfinite(scale) or scale <= 0 or metadata['depth_aligned_to'] != 'color':
            raise ValueError('Invalid D405 depth metadata')
        for field in ('color_clock', 'depth_clock'):
            if len({sample[field] for sample in samples}) != 1:
                raise ValueError('Camera clock changed within a recording')
    for sample in samples:
        relative = sample['frame_directory']
        if not isinstance(relative, str) or not relative:
            raise ValueError('Capture was not recorded with --sequence')
        path = (directory / relative).resolve()
        if path.parent != directory or not path.is_dir():
            raise ValueError('Invalid frame directory')
    return metadata


def load_frame(directory, source, index, metadata=None):
    metadata = load_metadata(directory, source) if metadata is None else metadata
    sample = metadata['samples'][index]
    folder = Path(directory) / sample['frame_directory']
    filename = 'color.ppm' if source == 'd405' else ('left.ppm' if (folder / 'left.ppm').exists() else 'left.png')
    bgr = cv2.imread(str(folder / filename))
    if bgr is None:
        raise ValueError(f'Missing RGB image: {folder}')
    depth = None
    if source == 'd405':
        raw = cv2.imread(str(folder / 'depth.pgm'), cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError(f'Missing/invalid depth image: {folder}')
        depth = raw.astype(np.float32) * metadata['depth_scale_m']
        depth[raw == 0] = np.nan
    return Frame(source, index, sample['host_received_monotonic_ns'],
                 sample['color_timestamp_ms'] if source == 'd405' else sample['image_timestamp_ns'],
                 sample['color_clock'] if source == 'd405' else 'zed_image_ns',
                 cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth)


def pair_receipts(d405_samples, zed_samples, max_skew_ms):
    """Nearest chronological one-to-one candidates, never reusing a frame."""
    if not np.isfinite(max_skew_ms) or max_skew_ms <= 0:
        raise ValueError('Pairing tolerance must be finite and positive')
    arrays = []
    for samples in (d405_samples, zed_samples):
        stamps = np.asarray([s['host_received_monotonic_ns'] for s in samples], dtype=np.int64)
        if not len(stamps) or np.any(stamps <= 0) or np.any(np.diff(stamps) <= 0):
            raise ValueError('Receipt timestamps must be nonempty and strictly increasing')
        arrays.append(stamps)
    first, second = arrays
    pairs = []
    next_index = 0
    for i, stamp in enumerate(first):
        if next_index >= len(second):
            break
        insertion = int(np.searchsorted(second, stamp))
        choices = {max(next_index, min(len(second) - 1, insertion)),
                   max(next_index, min(len(second) - 1, insertion - 1))}
        j = min(choices, key=lambda k: (abs(int(second[k]) - int(stamp)), k))
        skew = abs(int(second[j]) - int(stamp)) / 1e6
        if skew <= max_skew_ms:
            pairs.append({'d405_index': i, 'zed_index': j, 'receipt_skew_ms': skew})
            next_index = j + 1
    return pairs


def crop_rgb(rgb, roi=None, size=128):
    """Pixel ROI in the original frame, xyxy with exclusive upper bounds."""
    if roi is not None:
        if len(roi) != 4 or any(type(v) is not int for v in roi):
            raise ValueError('ROI requires four integer pixel coordinates')
        x0, y0, x1, y1 = roi
        if not (0 <= x0 < x1 <= rgb.shape[1] and 0 <= y0 < y1 <= rgb.shape[0]):
            raise ValueError('ROI is outside the image')
        rgb = rgb[y0:y1, x0:x1]
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)[None].copy()


def policy_images(wrist, side, rois=None):
    if wrist.source != 'd405' or side.source != 'zed':
        raise ValueError('Expected D405 wrist and ZED side frames')
    rois = {} if rois is None else rois
    if set(rois) - {'wrist_1', 'side_policy', 'side_classifier'}:
        raise ValueError('Unknown image crop')
    return {
        'wrist_1': crop_rgb(wrist.rgb, rois.get('wrist_1')),
        'side_policy': crop_rgb(side.rgb, rois.get('side_policy')),
        'side_classifier': crop_rgb(side.rgb, rois.get('side_classifier')),
    }

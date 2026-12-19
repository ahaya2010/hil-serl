"""Offline classifier resolution experiments over time-aligned original RGB.

Keep the recording/policy contract unchanged. Higher-resolution checkpoints
carry a separate input specification and are not deployable by the 128 actor.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .images import policy_image


def classifier_input_spec(contract, keys, size):
    if size not in (128, 224):
        raise ValueError('Supported classifier experiment sizes: 128, 224')
    return dict(version=1, source='recorded_observation' if size == 128 else 'aligned_raw_rgb',
                size=size, cameras={k:contract['images'][k]['preprocess'] for k in keys},
                interpolation='INTER_AREA', offline_only=size != 128)


def raw_observation(run, frame, contract, keys, size):
    """Match the committed observation exactly before regenerating its pixels."""
    if size != 224:
        raise ValueError('Raw experiment loader expects 224')
    timing = json.loads(frame['metadata_json'].item())['observation_timing']
    root = Path(run).resolve()
    images, evidence = {}, {}
    for key in keys:
        spec = contract['images'][key]['preprocess']
        ref = timing['cameras'][key]
        path = (root / ref['file']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Raw camera path escapes episode')
        if ref['image_preprocess'] != spec:
            raise ValueError('Raw camera crop differs from frozen contract')
        with np.load(path, allow_pickle=False) as data:
            rgb = data['rgb']
        if not np.array_equal(policy_image(rgb, spec)[None], frame['obs_'+key]):
            raise ValueError('Raw RGB does not reproduce committed 128 observation: '+str(path))
        x0,y0,x1,y1 = spec['crop_xyxy']
        images[key] = cv2.resize(rgb[y0:y1,x0:x1], (size,size), interpolation=cv2.INTER_AREA)[None]
        evidence[key] = dict(file=ref['file'], rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                             source_sequence=ref['sequence'], reproduces_128=True)
    return images, evidence

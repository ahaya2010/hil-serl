"""Deterministic camera preprocessing shared by capture, replay and rollout."""
import cv2
import numpy as np


def camera_preprocess(spec):
    crop, size = spec.get('crop_xyxy'), spec.get('raw_size')
    if crop is None and size is None:
        return None
    if (not isinstance(size, (list, tuple)) or len(size) != 2
            or any(type(v) is not int or v <= 0 for v in size)):
        raise ValueError('Camera raw_size must be [width, height] positive integers')
    if (not isinstance(crop, (list, tuple)) or len(crop) != 4
            or any(type(v) is not int for v in crop)):
        raise ValueError('Camera crop_xyxy must be four integer pixel coordinates')
    x0, y0, x1, y1 = crop
    if not (0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]):
        raise ValueError('Camera crop_xyxy lies outside raw_size')
    return dict(version=1, raw_size=list(size), crop_xyxy=list(crop),
                output_size=[128,128], color='RGB', interpolation='INTER_AREA')


def policy_image(rgb, spec=None):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError('Policy preprocessing requires uint8 RGB')
    if spec:
        if camera_preprocess(spec) != spec:
            raise ValueError('Unsupported image preprocessing contract')
        if list(rgb.shape[:2][::-1]) != spec['raw_size']:
            raise ValueError(f'Camera raw size {rgb.shape[:2][::-1]} differs from configured {spec["raw_size"]}')
        x0, y0, x1, y1 = spec['crop_xyxy']
        rgb = rgb[y0:y1, x0:x1]
    return cv2.resize(rgb, (128,128), interpolation=cv2.INTER_AREA)

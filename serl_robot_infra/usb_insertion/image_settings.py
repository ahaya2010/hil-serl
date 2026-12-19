"""Explicit camera ISP settings shared by capture and dataset contracts."""
import math


def validate_image_settings(kind, settings):
    if settings is None:
        return None
    if not isinstance(settings, dict) or not settings:
        raise ValueError('image_settings must be a nonempty brightness/gamma mapping')
    if kind not in ('realsense', 'zed') or set(settings) - {'brightness', 'gamma'}:
        raise ValueError('Unsupported camera image_settings')
    result = {}
    for name, value in settings.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError('Camera image settings must be finite numbers')
        if kind == 'zed':
            lo, hi = (0, 8) if name == 'brightness' else (1, 9)
            if int(value) != value or not lo <= value <= hi:
                raise ValueError(f'ZED {name} must be an integer in [{lo}, {hi}]')
            value = int(value)
        result[name] = value
    return result

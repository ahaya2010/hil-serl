"""Photo-based mounting topology with explicit unmeasured SE(3) parameters."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

LAYOUT_PATH = Path(__file__).parent / 'assets/pedestal_layout.json'


def load_layout(path=LAYOUT_PATH):
    value = json.loads(Path(path).read_text())
    if value.get('schema') != 'luoshi-mount-layout-v1' or set(value['mounts']) != {'left', 'right'}:
        raise ValueError('Expected two explicit mount transforms')
    for side in ('left', 'right'):
        mount = value['mounts'][side]
        for key in ('position_m', 'rpy_deg'):
            a = np.asarray(mount[key], float)
            if a.shape != (3,) or not np.isfinite(a).all():
                raise ValueError(f'Invalid {side} {key}')
    if value['mounts']['left']['position_m'] == value['mounts']['right']['position_m']:
        raise ValueError('Mount origins must be distinct')
    return value


LAYOUT = load_layout()
BASES = {s: np.array(v['position_m'], float) for s, v in LAYOUT['mounts'].items()}
BASE_ROTATIONS = {s: Rotation.from_euler('xyz', v['rpy_deg'], degrees=True).as_matrix()
                  for s, v in LAYOUT['mounts'].items()}
TASK_CENTER = np.array(LAYOUT['task_center_m'], float)

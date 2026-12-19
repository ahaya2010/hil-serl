#!/usr/bin/env python3
"""Compatibility entry for the finite action-chunk probe."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'serl_robot_infra'))
from luoshi_env import motion as _implementation
from luoshi_env.motion import *
if __name__ == '__main__':
    _implementation.main()
else:
    sys.modules[__name__] = _implementation

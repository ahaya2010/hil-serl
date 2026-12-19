"""Compatibility alias; implementation lives in the arm-independent module."""
import sys
from . import cartesian_control as _implementation
sys.modules[__name__] = _implementation

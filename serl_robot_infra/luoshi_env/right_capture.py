"""Compatibility alias; implementation lives in the arm-independent module."""
import sys
from . import capture as _implementation
sys.modules[__name__] = _implementation

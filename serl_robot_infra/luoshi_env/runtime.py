"""Runtime checks that do not construct a robot or open devices."""

import ctypes.util
import os
from pathlib import Path
import sys


def check_runtime_paths(environment=None, module_paths=()):
    """Reject disposable runs dependencies, including symlink targets.

    Only dependency paths are checked; episode/output directories belong in runs.
    This function uses the standard library and never opens hardware.
    """
    environment = os.environ if environment is None else environment
    candidates = [('python', sys.executable)]
    for key in ('LUOSHI_VENDOR_DIR', 'ZED_DIR'):
        if environment.get(key):
            candidates.append((key, environment[key]))
    for key in ('LUOSHI_LIBRARY_PATH', 'LD_LIBRARY_PATH', 'PYTHONPATH'):
        if environment.get(key):
            candidates.extend((key, value) for value in environment[key].split(os.pathsep))
    candidates.extend(('module', str(path)) for path in module_paths)
    checked = []
    for name, value in candidates:
        if not value:
            raise RuntimeError(f'{name} contains an empty dependency path')
        path = Path(value).expanduser().absolute()
        resolved = path.resolve()
        if 'runs' in path.parts or 'runs' in resolved.parts:
            raise RuntimeError(f'{name} depends on disposable runs data: {path} -> {resolved}. '
                               'Move runtime dependencies outside runs and update ar5-runtime.env.')
        exists = resolved.exists()
        if not exists and name not in ('LD_LIBRARY_PATH', 'PYTHONPATH'):
            raise RuntimeError(f'{name} dependency path does not exist: {path}')
        # cv2 may prepend optional search paths absent in Conda. Report those;
        # loaded files and explicitly configured runtime directories must exist.
        checked.append(dict(kind=name, path=str(path), resolved=str(resolved), exists=exists))
    return checked


def loaded_native_libraries():
    """Actual dlopen mappings supplement ldd and lazy wrapper imports on Linux."""
    maps = Path('/proc/self/maps')
    if not maps.exists():
        return []
    paths = set()
    for line in maps.read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith('/') and '.so' in fields[5]:
            paths.add(fields[5])
    return sorted(paths)


def check_spacemouse_backend():
    """Resolve HID functions, not just the Python wrapper's lazy import.

    easyhid can dlopen(None) when its native library is missing. Import then
    succeeds, but resolving hid_enumerate later fails when the operator starts.
    """
    try:
        import pyspacemouse
        from easyhid.easyhid import hidapi
        for name in ('hid_enumerate', 'hid_open_path', 'hid_read', 'hid_close'):
            getattr(hidapi, name)
    except Exception as exc:
        raise RuntimeError(
            'SpaceMouse native HID backend unavailable: libhidapi-hidraw.so.0. '
            'Check LUOSHI_LIBRARY_PATH in configs/local/ar5-runtime.env; '
            'a successful import of pyspacemouse alone is insufficient.'
        ) from exc
    return dict(native_library=ctypes.util.find_library('hidapi-hidraw'),
                python_module=pyspacemouse.__file__, symbols_resolved=True)

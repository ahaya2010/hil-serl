"""A missing native HID library must fail before cameras or robot startup."""

from pathlib import Path
import os
import shlex
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import luoshi_right_hil as recorder
from luoshi_env.right_runtime import check_spacemouse_backend, check_runtime_paths


class RuntimeTests(unittest.TestCase):
    def test_launcher_rejects_existing_runs_vendor_before_target_program(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor = root/'runs/fr3_usb_insert/vendor'
            vendor.mkdir(parents=True)
            runtime = root/'runtime.env'
            runtime.write_text('export LUOSHI_PYTHON='+shlex.quote(sys.executable)+'\n'
                               'export LUOSHI_VENDOR_DIR='+shlex.quote(str(vendor))+'\n'
                               'export LUOSHI_LIBRARY_PATH=""\nexport ZED_DIR=""\n')
            environment = dict(os.environ, LUOSHI_RUNTIME_ENV=str(runtime))
            launcher = Path(__file__).resolve().parents[1]/'scripts/luoshi_python.sh'
            result = subprocess.run(['bash', str(launcher), '-c', 'print("TARGET_STARTED")'],
                                    env=environment, capture_output=True, text=True, timeout=10)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('disposable runs', result.stderr)
            self.assertNotIn('TARGET_STARTED', result.stdout)

    def test_runs_dependency_rejected_even_when_directory_exists_or_is_symlinked(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vendor = root/'runs/fr3_usb_insert/vendor'
            vendor.mkdir(parents=True)
            alias = root/'stable-looking-vendor'
            alias.symlink_to(vendor, target_is_directory=True)
            for path in (vendor, alias):
                with self.assertRaisesRegex(RuntimeError, 'disposable runs'):
                    check_runtime_paths({'LUOSHI_VENDOR_DIR': str(path)})
                with self.assertRaisesRegex(RuntimeError, 'disposable runs'):
                    check_runtime_paths({}, module_paths=[path])
            with self.assertRaisesRegex(RuntimeError, 'does not exist'):
                check_runtime_paths({'LUOSHI_LIBRARY_PATH': str(root/'missing')})
            entries = check_runtime_paths({'LD_LIBRARY_PATH': str(root/'optional')})
            self.assertFalse(entries[-1]['exists'])

    def test_importable_wrapper_with_missing_native_symbols_is_rejected(self):
        modules = {'pyspacemouse': SimpleNamespace(__file__='fake-wrapper.py'),
                   'easyhid': SimpleNamespace(__path__=[]),
                   'easyhid.easyhid': SimpleNamespace(hidapi=object())}
        with patch.dict(sys.modules, modules):
            with self.assertRaisesRegex(RuntimeError, 'libhidapi-hidraw.so.0'):
                check_spacemouse_backend()

    def test_live_gate_fails_before_camera_discovery_or_output_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'must-not-start'
            with patch.object(sys, 'argv', ['luoshi_right_hil.py', '--backend', 'live',
                    '--execute', '--output', str(output)]), \
                    patch.dict('os.environ', LUOSHI_CHUNK_HOST='test-robot', LUOSHI_CHUNK_LOCAL_HOST='test-local'), \
                    patch.object(recorder, 'check_spacemouse_backend', side_effect=RuntimeError('missing HID')), \
                    patch.object(recorder, 'discover') as discover, \
                    patch.object(recorder, 'run') as run:
                with self.assertRaisesRegex(RuntimeError, 'missing HID'):
                    recorder.main()
                discover.assert_not_called()
                run.assert_not_called()
                self.assertFalse(output.exists())

    def test_synthetic_diagnostic_does_not_require_hid_or_hardware(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(sys, 'argv', ['luoshi_right_hil.py', '--backend', 'synthetic',
                    '--scripted', '--output', directory+'/run']), \
                    patch.object(recorder, 'check_spacemouse_backend') as check, \
                    patch.object(recorder, 'discover') as discover, \
                    patch.object(recorder, 'run', return_value=0):
                with self.assertRaises(SystemExit) as exit_info:
                    recorder.main()
                self.assertEqual(exit_info.exception.code, 0)
                check.assert_not_called()
                discover.assert_not_called()


if __name__ == '__main__':
    unittest.main()

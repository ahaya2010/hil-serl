#!/usr/bin/env python3
"""Check imports; --devices opens mouse/cameras only, never a robot connection."""

import argparse
from contextlib import ExitStack
import hashlib
import importlib
import json
import multiprocessing as mp
import os
from pathlib import Path
from queue import Empty
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'serl_robot_infra'))
from luoshi_env.right_runtime import check_spacemouse_backend, check_runtime_paths, loaded_native_libraries
from luoshi_env.right_control import load_teleop_reference
from usb_insertion.recording import atomic_json
from usb_insertion.session_lock import hardware_session
from record_luoshi_right import camera_process, discover


def check_devices(output, cameras, seconds, mouse_path):
    import pyspacemouse
    context = mp.get_context('spawn')
    channel, stop = context.Queue(512), context.Event()
    processes, completed = {}, {}
    frames = {source: [] for source in cameras}
    mouse = None
    reads, packets, last_axes = 0, 0, None
    error, cleanup = None, []

    def motion(state):
        nonlocal packets, last_axes
        last_axes = [state.x, state.y, state.z, state.roll, state.pitch, state.yaw]
        if not np.isfinite(last_axes).all():
            raise ValueError('Nonfinite mouse axes')
        packets += 1

    def drain():
        while True:
            try:
                event = channel.get_nowait()
            except Empty:
                return
            if event['kind'] == 'camera':
                frames[event['source']].append(event['payload'])
            elif event['kind'] == 'done':
                completed[event['source']] = event
                if event['error']:
                    raise RuntimeError(event['source']+': '+event['error'])

    try:
        options = dict(axis_convention=pyspacemouse.AxisConvention.ROS, dof_callback=motion)
        mouse = pyspacemouse.open_by_path(mouse_path, **options) if mouse_path else pyspacemouse.open(**options)
        if mouse is None:
            raise RuntimeError('SpaceMouse did not open')
        for source, serial in cameras.items():
            process = context.Process(target=camera_process,
                args=(str(output), source, serial, channel, stop))
            process.start()
            processes[source] = process
        deadline, streaming_since = time.monotonic()+35, None
        while True:
            mouse.read()
            reads += 1
            drain()
            if stop.is_set() or any(p.exitcode is not None for p in processes.values()):
                raise RuntimeError('Camera worker stopped during runtime check')
            now = time.monotonic()
            if all(frames.values()) and streaming_since is None:
                streaming_since = now
            if streaming_since is not None and now-streaming_since >= seconds:
                break
            if now > deadline:
                raise TimeoutError('Both cameras did not stream within the deadline')
            time.sleep(.001)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
    finally:
        stop.set()
        deadline = time.monotonic()+15
        while any(p.is_alive() for p in processes.values()) and time.monotonic() < deadline:
            try:
                drain()
            except Exception as exc:
                cleanup.append(str(exc))
            time.sleep(.005)
        for name, process in processes.items():
            process.join(timeout=.1)
            if process.is_alive():
                cleanup.append(name+' camera cleanup timed out')
                process.terminate()  # This tool never creates a robot process.
                process.join(timeout=2)
            elif process.exitcode != 0:
                cleanup.append(name+' exited '+str(process.exitcode))
        try:
            drain()
        except Exception as exc:
            cleanup.append(str(exc))
        if mouse is not None:
            try:
                mouse.close()
            except Exception as exc:
                cleanup.append('mouse: '+str(exc))
        channel.close()

    checked = {}
    for source, rows in frames.items():
        shapes = set()
        for row in rows:
            with np.load(output/row['file'], allow_pickle=False) as saved:
                rgb = saved['rgb']
                assert rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[-1] == 3
                shapes.add(tuple(rgb.shape))
                metadata = json.loads(str(saved['metadata_json']))
                assert metadata['saved_index'] == row['saved_index']
                if source == 'right_wrist':
                    assert saved['depth_raw'].shape == rgb.shape[:2]
                    assert saved['depth_raw'].dtype == np.uint16
        checked[source] = dict(frames=len(rows), rgb_shapes=sorted(shapes), raw_files_reopened=True)
    passed = (error is None and not cleanup and set(completed) == set(cameras)
              and all(len(rows) >= 10 for rows in frames.values()) and reads > 0)
    return dict(status='passed' if passed else 'failed', error=error, cleanup_errors=cleanup,
        cleanup_confirmed=not cleanup and set(completed)==set(cameras),
        cameras=checked, mouse=dict(opened=mouse is not None, read_calls=reads,
            fresh_axis_packets=packets, last_axes=last_axes,
            note='Idle cached reads do not prove fresh six-axis motion packets'), children=completed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--devices', action='store_true', help='Open/read/close cameras and HID; no robot')
    parser.add_argument('--seconds', type=float, default=3.)
    parser.add_argument('--d405-serial', default=os.environ.get('LUOSHI_HIL_D405_SERIAL'))
    parser.add_argument('--zed-serial', default=os.environ.get('LUOSHI_HIL_ZED_SERIAL'))
    parser.add_argument('--mouse-path')
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or not 1 <= args.seconds <= 10:
        parser.error('seconds must be 1..10')
    output = args.output.resolve()
    if output == ROOT/'xcore' or ROOT/'xcore' in output.parents:
        parser.error('Output must be outside protected xcore')
    output.mkdir(parents=True, exist_ok=False)
    os.chdir(output)
    report = dict(status='failed', robot_connected=False, motion_enabled=False,
                  mode='devices_no_robot' if args.devices else 'imports_only')
    try:
        report['dependency_paths'] = check_runtime_paths()
        report['hid_backend'] = check_spacemouse_backend()
        modules = {}
        for name in ('numpy', 'cv2', 'pyrealsense2', 'pyspacemouse', 'pyzed.sl',
                     'gymnasium', 'serl_launcher.data.data_store'):
            module = importlib.import_module(name)
            modules[name] = dict(path=module.__file__, version=getattr(module, '__version__', None))
        sys.path.insert(0, str(ROOT/'xcore/xcoresdk_python-v0.7.1.ar_6'))
        from Release.linux import xCoreSDK_python as sdk  # No ArRobot construction.
        modules['xcore'] = dict(path=sdk.__file__)
        report['modules'] = modules
        native = loaded_native_libraries()
        report['loaded_native_libraries'] = native
        report['loaded_dependency_paths'] = check_runtime_paths(module_paths=[
            *[m.__file__ for m in tuple(sys.modules.values()) if getattr(m, '__file__', None)
              and not m.__file__.startswith('<')], *native])
        executable = shutil.which('ffmpeg')
        if executable is None:
            raise RuntimeError('ffmpeg is required for offline replay verification videos')
        check_runtime_paths(module_paths=[executable])
        result = subprocess.run([executable, '-version'], capture_output=True, text=True, check=True)
        report['ffmpeg'] = dict(path=executable, version=result.stdout.splitlines()[0])
        report['teleop_reference'] = load_teleop_reference()
        if args.devices:
            cameras = discover(args.d405_serial, args.zed_serial)
            with ExitStack() as stack:
                for key in sorted(['right-capture', *cameras.values()]):
                    name = hashlib.sha256(key.encode()).hexdigest()[:24]
                    stack.enter_context(hardware_session(Path('/tmp')/('luoshi-capture-'+name+'.lock')))
                report['devices'] = check_devices(output, cameras, args.seconds, args.mouse_path)
            report['status'] = report['devices']['status']
        else:
            report['status'] = 'passed'
    except BaseException as exc:
        report.update(status='failed', error=f'{type(exc).__name__}: {exc}')
    atomic_json(output/'report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())

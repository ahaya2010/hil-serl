"""Hardware adapters. Each source owns a worker; no camera read in the 20 Hz loop."""

import json
import os
from pathlib import Path
import socket
import subprocess
from threading import Condition, Event, Thread
import time

import numpy as np

from .timing import Sample
from .camera_calibration import realsense_calibration, zed_calibration
from .image_settings import validate_image_settings


class Worker:
    def __init__(self, function, name):
        self.stop = Event()
        self.error = None

        def run():
            try:
                function(self.stop)
            except Exception as error:
                self.error = error

        self.thread = Thread(target=run, name=name, daemon=True)
        self.thread.start()

    def check(self):
        if self.error:
            raise RuntimeError(f'{self.thread.name}: {self.error}') from self.error
        if not self.thread.is_alive() and not self.stop.is_set():
            raise RuntimeError(f'{self.thread.name}: worker exited')

    def close(self):
        self.stop.set()
        self.thread.join(timeout=6)
        if self.thread.is_alive():
            raise RuntimeError(f'{self.thread.name}: worker did not stop')


def _configure_d405_image(device, rs, settings=None):
    """Apply local D405 ISP settings and return their actual SDK values."""
    requested = validate_image_settings('realsense', settings)
    if requested is None:
        requested = {name: os.environ[key] for name, key in (
            ('brightness', 'D405_RGB_BRIGHTNESS'), ('gamma', 'D405_RGB_GAMMA'))
            if key in os.environ}
    if not requested:
        return {}
    if 'D405' not in device.get_info(rs.camera_info.name):
        if settings is not None:
            raise ValueError('Explicit D405 image settings require a D405 device')
        return {}
    sensor = device.first_depth_sensor()
    settings = []
    for name, raw in requested.items():
        option = getattr(rs.option, name)
        if not sensor.supports(option) or sensor.is_option_read_only(option):
            raise ValueError(f'D405 {name} is not writable')
        value = float(raw)
        limits = sensor.get_option_range(option)
        if not np.isfinite(value) or not limits.min <= value <= limits.max:
            raise ValueError(f'D405 {name} must be in [{limits.min}, {limits.max}]')
        if limits.step and not np.isclose((value-limits.min)/limits.step,
                                          round((value-limits.min)/limits.step)):
            raise ValueError(f'D405 {name} must use steps of {limits.step}')
        settings.append((name, option, value))
    for name, option, value in settings:
        sensor.set_option(option, value)
    actual = {name: sensor.get_option(option) for name, option, _ in settings}
    if any(not np.isclose(actual[name], value, rtol=0, atol=1e-5)
           for name, _, value in settings):
        raise RuntimeError(f'D405 image settings readback differs: {actual}')
    return actual


def realsense_worker(buffer, serial, source='wrist_1', image_settings=None,
                     *, resolution=(640, 480), fps=30):
    """RGB + aligned depth; recording defaults remain 640x480 at 30 FPS."""
    def acquire(stop):
        import pyrealsense2 as rs
        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_device(serial)
        width, height = resolution
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        started = False
        try:
            profile = pipeline.start(config)
            started = True
            scale = profile.get_device().first_depth_sensor().get_depth_scale()
            applied_settings = _configure_d405_image(profile.get_device(), rs, image_settings)
            calibration = realsense_calibration(profile, rs)
            if applied_settings:
                calibration['image_settings'] = applied_settings
            align = rs.align(rs.stream.color)
            while not stop.is_set():
                began = time.monotonic_ns()
                frames = pipeline.wait_for_frames(2000)
                received = time.monotonic_ns()  # Before alignment/copy/encoding.
                aligned = align.process(frames)
                color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
                if not color or not depth:
                    raise RuntimeError('Missing color/depth frame')
                rgb = np.asanyarray(color.get_data()).copy()
                depth_raw = np.asanyarray(depth.get_data()).copy()
                ready = time.monotonic_ns()
                buffer.append(Sample(source, int(color.get_frame_number()), received,
                    color.get_timestamp(), str(color.get_frame_timestamp_domain()), dict(
                        rgb=rgb, depth_raw=depth_raw, depth_scale_m=scale, calibration=calibration,
                        acquisition_timing=dict(wait_ms=(received-began)/1e6,
                            processing_ms=(ready-received)/1e6, ready_monotonic_ns=ready),
                        depth_frame=int(depth.get_frame_number()), depth_time_ms=depth.get_timestamp(),
                        depth_clock=str(depth.get_frame_timestamp_domain()))))
        finally:
            if started:
                pipeline.stop()
    return Worker(acquire, 'd405-' + source)


def _configure_zed_image(camera, sl, image_settings=None):
    """Apply local ZED ISP settings and preserve SDK readback in recordings."""
    settings = []
    requested = validate_image_settings('zed', image_settings)
    for name, key, minimum, maximum in (
            ('brightness', 'ZED_RGB_BRIGHTNESS', 0, 8),
            ('gamma', 'ZED_RGB_GAMMA', 1, 9)):
        if requested is not None and name not in requested:
            continue
        if requested is None and key not in os.environ:
            continue
        value = requested[name] if requested is not None else int(os.environ[key])
        if not minimum <= value <= maximum:
            raise ValueError(f'{key} must be in [{minimum}, {maximum}]')
        settings.append((name, getattr(sl.VIDEO_SETTINGS, name.upper()), value))
    actual = {}
    for name, option, value in settings:
        status = camera.set_camera_settings(option, value)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'ZED set {name}: {status}')
        status, readback = camera.get_camera_settings(option)
        if status != sl.ERROR_CODE.SUCCESS or readback != value:
            raise RuntimeError(f'ZED {name} readback: {status}, expected {value}, got {readback}')
        actual[name] = readback
    return actual


def zed_worker(buffer, serial=None, image_settings=None, *, resolution='HD720', fps=30):
    """One ZED left RGB stream; policy/classifier crops reuse the same frame."""
    def acquire(stop):
        import cv2
        import pyzed.sl as sl
        camera = sl.Camera()
        init = sl.InitParameters()
        init.camera_resolution = getattr(sl.RESOLUTION, resolution)
        init.camera_fps = fps
        init.depth_mode = sl.DEPTH_MODE.NONE
        if serial:
            init.set_from_serial_number(int(serial))
        status = camera.open(init)
        if status != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f'ZED open: {status}')
        image = sl.Mat()
        sequence = 0
        warmup_frames, previous_device_ns = 0, None
        repeated_grabs = 0
        last_new_frame_ns = time.monotonic_ns()
        try:
            applied_settings = _configure_zed_image(camera, sl, image_settings)
            calibration = zed_calibration(camera)
            if applied_settings:
                calibration['image_settings'] = applied_settings
            while not stop.is_set():
                began = time.monotonic_ns()
                status = camera.grab()
                received = time.monotonic_ns()
                if status != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f'ZED grab: {status}')
                device_ns = camera.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                # Do not publish startup frames until the SDK image clock has
                # advanced consistently. Later resets still fail SensorBuffer's
                # strict checks; no recorded frame gets a fabricated timestamp.
                if warmup_frames < 15:
                    if device_ns > 0 and (previous_device_ns is None or device_ns > previous_device_ns):
                        warmup_frames += 1
                    else:
                        warmup_frames = 0
                    previous_device_ns = device_ns
                    last_new_frame_ns = received
                    continue
                # SUCCESS can return the previous SDK image. Do not stamp it as
                # a new observation; the normal freshness watchdog remains active.
                if device_ns == previous_device_ns:
                    repeated_grabs += 1
                    if received-last_new_frame_ns > 500_000_000:
                        raise RuntimeError('ZED image timestamp frozen for over 500 ms')
                    stop.wait(.001)
                    continue
                if device_ns < previous_device_ns:
                    raise RuntimeError(f'ZED image timestamp regressed: {previous_device_ns} -> {device_ns}')
                previous_device_ns, last_new_frame_ns = device_ns, received
                status = camera.retrieve_image(image, sl.VIEW.LEFT, sl.MEM.CPU)
                retrieved = time.monotonic_ns()
                if status != sl.ERROR_CODE.SUCCESS:
                    raise RuntimeError(f'ZED retrieve image: {status}')
                # SDK delivers BGRA; copy and convert to the HIL-SERL RGB contract.
                rgb = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2RGB)
                ready = time.monotonic_ns()
                buffer.append(Sample('side_policy', sequence, received, int(device_ns),
                                     'zed_image_ns', dict(rgb=rgb, calibration=calibration,
                                         repeated_grabs_skipped=repeated_grabs, acquisition_timing=dict(
                                         grab_ms=(received-began)/1e6,
                                         retrieve_ms=(retrieved-received)/1e6,
                                         copy_ms=(ready-retrieved)/1e6,
                                         ready_monotonic_ns=ready))))
                sequence += 1
        finally:
            camera.close()
    return Worker(acquire, 'zed')


def native_environment(directory):
    directory = Path(directory).resolve()
    env = os.environ.copy()
    paths = [directory / 'libfranka-root/usr/lib', directory / 'deps-root/usr/lib/x86_64-linux-gnu',
             directory / 'deps-root/lib/x86_64-linux-gnu']
    env['LD_LIBRARY_PATH'] = os.pathsep.join(map(str, paths)) + os.pathsep + env.get('LD_LIBRARY_PATH', '')
    return env


def network_snapshot():
    """Read local NIC counters only; never probe the robot or alter networking."""
    stamp = time.monotonic_ns()
    host = os.environ.get('FR3_ROBOT_HOST')
    if not host:
        return dict(available=False, received_monotonic_ns=stamp, reason='robot_host_not_configured')
    try:
        route = subprocess.run(['ip', '-j', 'route', 'get', host], check=True,
                               capture_output=True, text=True, timeout=1)
        interface = json.loads(route.stdout)[0]['dev']
        if not isinstance(interface, str) or Path(interface).name != interface:
            raise ValueError('Invalid network interface')
        root = Path('/sys/class/net') / interface / 'statistics'
        counters = {key: int((root / key).read_text()) for key in (
            'rx_packets', 'rx_errors', 'rx_crc_errors', 'rx_missed_errors', 'rx_dropped', 'tx_errors')}
        return dict(available=True, received_monotonic_ns=time.monotonic_ns(),
                    interface=interface, counters=counters)
    except Exception as error:
        # Command errors can contain the robot address. Do not persist them.
        return dict(available=False, received_monotonic_ns=stamp,
                    reason=f'counter_read_failed:{type(error).__name__}')


def network_report(before, after):
    report = dict(before=before, after=after, comparable=False,
                  scope='interface_counters_during_session_not_per_packet_or_robot_only')
    if (before.get('available') and after.get('available')
            and before['interface'] == after['interface']):
        delta = {key: after['counters'][key] - value for key, value in before['counters'].items()}
        if all(value >= 0 for value in delta.values()):
            report.update(comparable=True, delta=delta)
        else:
            report['reason'] = 'counter_reset_during_session'
    return report


def communication_diagnosis(failure, network):
    """Explain a confirmed native communication fault; retain the original error.

    NIC counters cover the whole interface, so do not infer a failed cable or
    blame a particular packet, kernel or thread from these counters alone.
    """
    failure = failure or ''
    if not ('communication_constraints_violation' in failure
            or ('control_command_success_rate:' in failure and 'packets lost in a row' in failure)):
        return None
    delta = network.get('delta', {}) if network and network.get('comparable') else {}
    errors = {key: delta[key] for key in ('rx_crc_errors', 'rx_errors', 'rx_missed_errors',
                                        'rx_dropped', 'tx_errors') if key in delta}
    receive_errors = any(errors.get(key, 0) > 0 for key in ('rx_crc_errors', 'rx_errors'))
    message = '机器人报告控制通信质量故障。'
    if receive_errors:
        message += (f'本轮网口 CRC +{errors.get("rx_crc_errors", 0)}、'
                    f'接收错误 +{errors.get("rx_errors", 0)}；需排查链路/网卡，'
                    '不能通过调整轨迹或力阈值消除。')
    else:
        message += '尚无本轮网口接收错误证据；需结合链路与实时调度排查。'
    return dict(kind='robot_control_communication_failure', network_receive_errors=receive_errors,
                interface=(network or {}).get('after', {}).get('interface'), counter_delta=errors,
                component_root_cause_confirmed=False, message=message,
                check_command='bash scripts/fr3_usb_python.sh scripts/fr3_link_check.py')


def native_error(log_path, detail):
    host = os.environ.get('FR3_ROBOT_HOST')
    if host:
        detail = detail.replace(host, '<robot-host>')
    return RuntimeError(f'Native backend stopped: {detail}; log: {log_path}')


def backend_error(log_path, fallback):
    """Expose the native stop reason instead of hiding it behind socket reset."""
    try:
        lines = Path(log_path).read_text(errors='replace').strip().splitlines()
        detail = lines[-1] if lines else fallback
    except OSError:
        detail = fallback
    return native_error(log_path, detail)


class NativeBridge:
    def __init__(self, buffer, binary, log_path, environment, limits=None):
        self.socket, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        self.socket.settimeout(.5)
        self.acks, self.condition = {}, Condition()
        self.receive_error = None
        self.closing = Event()
        self.session = None
        self.log = Path(log_path).open('x')
        self.log_path = log_path
        command = [str(Path(binary).resolve()), '--monitor' if limits is None else '--control', str(child.fileno())]
        if limits is not None:
            command.append(str(Path(limits).resolve()))
        try:
            self.process = subprocess.Popen(command, pass_fds=(child.fileno(),), env=environment,
                                            stdout=self.log, stderr=self.log)
        except BaseException:
            self.log.close()
            self.socket.close()
            raise
        finally:
            child.close()

        def receive_packets(stop):
            sequence = 0
            while not stop.is_set():
                try:
                    packet = self.socket.recv(65536)
                except socket.timeout:
                    if self.process.poll() is not None:
                        if self.closing.is_set():
                            break
                        raise backend_error(log_path, 'Backend exited')
                    continue
                except OSError as error:
                    if stop.is_set():
                        break
                    raise backend_error(log_path, str(error)) from error
                if not packet:
                    if stop.is_set() or self.closing.is_set():
                        break
                    raise backend_error(log_path, 'Backend closed')
                value = json.loads(packet)
                if value['type'] == 'control_session':
                    self.session = value
                elif value['type'] == 'ack':
                    with self.condition:
                        self.acks[value['accepted_sequence']] = value
                        self.condition.notify_all()
                elif value['type'] == 'error':
                    raise native_error(log_path, value['error'])
                elif not self.closing.is_set():
                    buffer.append(Sample('robot', sequence, value['host_received_monotonic_ns'],
                                         value['robot_time_ms'], 'franka_robot_ms', value))
                    sequence += 1

        def receive(stop):
            try:
                receive_packets(stop)
            except Exception as error:
                with self.condition:
                    self.receive_error = error
                    self.condition.notify_all()
                raise

        self.worker = Worker(receive, 'fr3-native-receiver')

    def command(self, sequence, action, enabled):
        self.worker.check()
        sent = time.monotonic_ns()
        value = dict(sequence=sequence, sent_monotonic_ns=sent,
                     action=np.asarray(action).tolist(), enabled=bool(enabled))
        self.socket.send(json.dumps(value, allow_nan=False).encode())
        return value

    def acknowledgement(self, sequence, timeout=.04):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                if self.receive_error is not None:
                    raise self.receive_error
                self.worker.check()
                if sequence in self.acks:
                    return self.acks.pop(sequence)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f'No command acknowledgement within {timeout * 1000:g} ms')
                self.condition.wait(remaining)

    def close(self):
        # Keep draining IPC until the backend has finished its validated brake.
        # Stopping the receiver first can fill the state socket during shutdown.
        self.closing.set()
        try:
            self.socket.send(b'{"stop":true}')
        except OSError:
            pass
        try:
            self.process.wait(timeout=5)
            if self.process.returncode != 0:
                raise backend_error(self.log_path, f'Backend failed (exit {self.process.returncode})')
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
                raise RuntimeError('Backend could not confirm stop; check physical robot')
            raise RuntimeError('Backend needed termination; normal stop was not confirmed')
        finally:
            self.worker.stop.set()
            self.socket.close()
            self.worker.close()
            self.log.close()

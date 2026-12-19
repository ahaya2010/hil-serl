"""Bounded dual AR5 control with explicit SDK dispatch receipts.

No SDK is imported and no connection is opened by constructing this driver.
Only ``prepare()`` after construction with ``execute=True`` may connect. The
SDK adapter uses the AR SDK's documented local FK/Jacobian and ServoJ APIs;
model consistency is checked against measured flange pose before arming.

``command`` is a normalized Cartesian *increment* for each arm, in that arm's
base coordinates. It returns after both first SDK sends have returned. That is
not a controller acknowledgement or proof the target has been reached. The
reference and limiter state are observable; there is no future action queue.
Ordinary Python/SDK calls are not hard real time. A stuck SDK worker is reported
as an unconfirmed stop and cannot be made safe by terminating its process.
"""

from datetime import timedelta
import hashlib
import fcntl
import importlib
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import sys
import sysconfig
import threading
import tempfile
import time

import numpy as np
from scipy.spatial.transform import Rotation

ARMS = ('left', 'right')


def _array(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name}: expected finite {shape}')
    return result


def _pose(value, name='pose'):
    value = _array(value, (4, 4), name)
    rotation = value[:3, :3]
    if (not np.allclose(value[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError(f'{name}: expected a proper homogeneous transform')
    return value


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value <= 0:
        raise ValueError(f'{name} must be finite and positive')
    return float(value)


def validate_driver_config(config, *, live=False):
    """Pure structure/readiness validation, without SDK import, files or devices.

    ``live=True`` additionally requires a reviewed configuration, exact model
    names and an extension checksum. It deliberately does not read environment
    values or assert that the installed hardware has passed commissioning.
    """
    if set(config.get('arms', {})) != set(ARMS):
        raise ValueError('Driver requires explicitly ordered left and right arms')
    c = dict(config)
    defaults = dict(servo_hz=50., command_timeout_s=.2, dispatch_timeout_s=.1,
                    feedback_timeout_s=.1, max_state_skew_s=.04,
                    startup_timeout_s=15., shutdown_timeout_s=5.,
                    max_joint_speed=.15, max_joint_acceleration=.5,
                    max_joint_step=.03, max_reference_translation=.01,
                    max_reference_rotation=.1, max_lateness_s=.01,
                    min_tcp_separation=.05)
    for key, default in defaults.items():
        c[key] = _positive(c.get(key, default), key)
    if not 10 <= c['servo_hz'] <= 125:
        raise ValueError('servo_hz must be 10..125; verify the selected SDK period')
    if c['dispatch_timeout_s'] >= c['command_timeout_s']:
        raise ValueError('Dispatch timeout must be shorter than the command watchdog')
    c['action_scale'] = _array(c.get('action_scale'), (6,), 'action_scale')
    if np.any(c['action_scale'] <= 0):
        raise ValueError('action_scale must be positive, in metres/radians per policy step')
    if (np.linalg.norm(c['action_scale'][:3]) > c['max_reference_translation']
            or np.linalg.norm(c['action_scale'][3:]) > c['max_reference_rotation']):
        raise ValueError('A single maximum action exceeds the measured TCP tracking bound')
    if c['max_joint_speed'] / c['servo_hz'] > c['max_joint_step']:
        raise ValueError('One servo step exceeds the measured joint tracking bound')
    if (c['max_state_skew_s'] > c['feedback_timeout_s']
            or c['max_lateness_s'] >= c['command_timeout_s']):
        raise ValueError('Timing limits exceed feedback/command watchdog bounds')
    for name in ARMS:
        arm = c['arms'][name]
        _pose(arm['flange_T_tcp'], name + '.flange_T_tcp')
        _pose(arm['world_T_base'], name + '.world_T_base')
        low = _array(arm['workspace_low'], (3,), name + '.workspace_low')
        high = _array(arm['workspace_high'], (3,), name + '.workspace_high')
        if np.any(low >= high):
            raise ValueError('Empty TCP workspace: ' + name)
        if (not isinstance(arm.get('host_env'), str)
                or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', arm['host_env']) is None):
            raise ValueError('Robot address must be supplied by a named environment variable')
    if len({c['arms'][name]['host_env'] for name in ARMS}) != 2:
        raise ValueError('Use different environment variable names for the two robot endpoints')
    if live:
        if c.get('reviewed') is not True:
            raise ValueError('Live driver configuration must be explicitly reviewed')
        if (not isinstance(c.get('sdk_sha256'), str)
                or re.fullmatch(r'[0-9a-f]{64}', c['sdk_sha256']) is None):
            raise ValueError('Live driver requires an exact lowercase SDK extension SHA256')
        for key, default in (('sdk_path_env', 'LUOSHI_SDK_PATH'),
                             ('local_host_env', 'LUOSHI_LOCAL_HOST')):
            value = c.get(key, default)
            if not isinstance(value, str) or re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', value) is None:
                raise ValueError(key + ' must name an environment variable')
        for name in ARMS:
            model = c['arms'][name].get('expected_model')
            if not isinstance(model, str) or not model.strip() or model != model.strip():
                raise ValueError(name + ': exact controller expected_model is required')
    return c


def joint_reference_step(position, velocity, target, period, max_speed, max_acceleration):
    """Acceleration-bounded discrete stopping profile for one ServoJ tick.

    The stopping envelope includes this tick and all later braking ticks. A
    fixed reachable target approached from rest cannot be overshot; a changed
    target may require braking past it, without pretending velocity is zero.
    Both returned arrays are controller state and belong in observations.
    """
    error = target - position
    velocity_step = max_acceleration * period
    braking_ticks = np.floor((np.sqrt(1 + 8 * np.abs(error) / (period * velocity_step)) - 1) / 2) + 1
    stopping_speed = np.abs(error) / (period * braking_ticks) + velocity_step * (braking_ticks - 1) / 2
    desired = np.sign(error) * np.minimum(stopping_speed, max_speed)
    updated_velocity = velocity + np.clip(desired - velocity, -velocity_step, velocity_step)
    return position + updated_velocity * period, updated_velocity


def target_pose(reference, measured, action, arm, config, *, reset_reference=False):
    """Base-frame increment; zero input/epoch reset cancels the previous goal."""
    action = _array(action, (6,), 'arm action')
    if np.any(np.abs(action) > 1.):
        raise ValueError('Normalized action exceeds [-1, 1]')
    measured = _pose(measured)
    pose = measured.copy() if reset_reference or not np.any(action) else _pose(reference).copy()
    step = action * config['action_scale']
    pose[:3, 3] += step[:3]
    pose[:3, :3] = Rotation.from_rotvec(step[3:]).as_matrix() @ pose[:3, :3]
    _check_tcp_target(pose, measured, arm, config)
    return pose


def _check_tcp_target(pose, measured, arm, config):
    """Validate both requested Cartesian goals and each smoothed ServoJ target."""
    if (np.any(pose[:3, 3] < arm['workspace_low'])
            or np.any(pose[:3, 3] > arm['workspace_high'])):
        raise RuntimeError('TCP target outside reviewed workspace')
    error = np.linalg.norm(pose[:3, 3] - measured[:3, 3])
    angle = np.linalg.norm(Rotation.from_matrix(pose[:3, :3] @ measured[:3, :3].T).as_rotvec())
    if error > config['max_reference_translation'] or angle > config['max_reference_rotation']:
        raise RuntimeError('Reference exceeds measured TCP tracking bound')


class EndpointLocks:
    """Exclusive local ownership for this driver's robot endpoints; no IP in filenames."""

    def __init__(self, hosts):
        self.files = []
        directory = Path(tempfile.gettempdir()) / f'hil-serl-luoshi-{os.getuid()}'
        directory.mkdir(mode=0o700, exist_ok=True)
        try:
            for host in sorted(hosts):
                path = directory / (hashlib.sha256(host.encode()).hexdigest() + '.lock')
                stream = path.open('a')
                try:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    stream.close()
                    raise RuntimeError('Robot endpoint is already owned by another luoshi driver')
                self.files.append(stream)
                if Path(str(path) + '.unconfirmed').exists():
                    raise RuntimeError('Previous hardware stop unconfirmed; inspect the robot and explicitly clear its local interlock')
        except BaseException:
            self.close()
            raise

    def close(self):
        for stream in self.files:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()
        self.files = []

    def mark_unconfirmed(self):
        """Persist the interlock across object cleanup and controlling process exit."""
        for stream in self.files:
            with Path(stream.name + '.unconfirmed').open('w') as marker:
                marker.write('Hardware stop was not confirmed. Operator inspection required before clearing this interlock.\n')
                marker.flush()
                os.fsync(marker.fileno())


def validate_local_kinematics(fk, jacobian, q, reported_flange):
    """Read-only FK/finite-difference Jacobian consistency before enabling motion."""
    q = _array(q, (7,), 'model check q')
    reported = _pose(reported_flange)
    expected = _pose(fk(q))
    if (np.linalg.norm(expected[:3, 3] - reported[:3, 3]) > .002
            or np.linalg.norm(Rotation.from_matrix(expected[:3, :3] @ reported[:3, :3].T).as_rotvec()) > .01):
        raise RuntimeError('SDK local FK does not match measured AR flange; model is not validated')
    numerical = np.empty((6, 7))
    epsilon = 1e-6
    for index in range(7):
        delta = np.eye(7)[index] * epsilon
        plus, minus = _pose(fk(q + delta)), _pose(fk(q - delta))
        numerical[:3, index] = (plus[:3, 3] - minus[:3, 3]) / (2 * epsilon)
        numerical[3:, index] = Rotation.from_matrix(plus[:3, :3] @ minus[:3, :3].T).as_rotvec() / (2 * epsilon)
    if not np.allclose(jacobian(q), numerical, atol=2e-4, rtol=.01):
        raise RuntimeError('SDK Jacobian does not agree with flange FK; coordinate convention unverified')


def _sdk_call(obj, method, *args):
    error = {}
    result = getattr(obj, method)(*args, error)
    if error.get('ec') != 0:
        raise RuntimeError(f'{method}: SDK error {error}')
    return result


def verify_sdk(config):
    """Load the explicitly pinned local extension, without constructing a robot."""
    name = config.get('sdk_path_env', 'LUOSHI_SDK_PATH')
    directory = Path(os.environ.get(name, '')).expanduser()
    extension = directory / ('xCoreSDK_python' + sysconfig.get_config_var('EXT_SUFFIX'))
    if not os.environ.get(name) or not extension.is_file():
        raise ValueError(f'Set {name} to the SDK directory for this Python ABI')
    expected = config.get('sdk_sha256')
    actual = hashlib.sha256(extension.read_bytes()).hexdigest()
    if not isinstance(expected, str) or len(expected) != 64 or actual != expected:
        raise ValueError('SDK extension SHA256 is missing or does not match')
    if 'xCoreSDK_python' in sys.modules:
        loaded = Path(sys.modules['xCoreSDK_python'].__file__).resolve()
        if loaded != extension.resolve():
            raise RuntimeError('Another xCore SDK was already imported')
    sys.path.insert(0, str(directory.resolve()))
    try:
        sdk = importlib.import_module('xCoreSDK_python')
    finally:
        sys.path.pop(0)
    if Path(sdk.__file__).resolve() != extension.resolve():
        raise RuntimeError('SDK loader did not load the pinned extension')
    version = sdk.BaseRobot.sdkVersion()
    expected_version = config.get('expected_sdk_version')
    if expected_version and version != expected_version:
        raise ValueError('SDK version does not match configured version')
    return sdk, {'sha256': actual, 'version': version}


class RokaeSDKArm:
    """One SDK connection, used exclusively in one child process.

    Requires a validated local model (FK and Jacobian) for the exact AR variant.
    Unsupported model capability is a startup error, never a fallback model.
    Startup requires an already powered, automatic, idle arm. It changes only
    motion-control mode and ServoJ settings; power, payload and safety limits
    are never modified. Hardware setup is a separate operator action.
    """

    simulated = False

    def __init__(self, arm_name, config):
        self.name, self.config = arm_name, config
        self.arm = config['arms'][arm_name]
        self.robot = self.rt = None
        self.receiving = self.started = self.servo = False
        self.last_state = None

    def prepare(self):
        self.sdk, self.sdk_info = verify_sdk(self.config)
        host = os.environ.get(self.arm['host_env'])
        local = os.environ.get(self.config.get('local_host_env', 'LUOSHI_LOCAL_HOST'))
        if not host or not local:
            raise ValueError('Both robot and local interface address environment variables are required')
        s = self.sdk
        self.robot = s.ArRobot()
        self.robot.connectToRobot(host, local)
        info = _sdk_call(self.robot, 'robotInfo')
        if info.joint_num != 7 or str(info.type) != self.arm.get('expected_model'):
            raise RuntimeError('Measured AR model/axis count does not match configured arm')
        self._idle_check()
        limits = s.PyTypeVectorArrayDouble2()
        if not _sdk_call(self.robot, 'getSoftLimit', limits):
            raise RuntimeError('Controller soft joint limits must already be enabled')
        self.bounds = _array(limits.content(), (7, 2), 'soft joint limits')
        if np.any(self.bounds[:, 0] >= self.bounds[:, 1]):
            raise RuntimeError('Controller returned invalid joint limits')
        # The AR SDK supplies this constructor. Some AR firmwares do not expose
        # a suitable local model; they fail here/at FK comparison before motion.
        self.model = s.model.xmateModel_1_7(self.robot)
        state = self._queried_state()
        reported = _pose(np.asarray(
            _sdk_call(self.robot, 'cartPosture', s.CoordinateType.flangeInBase).pos).reshape(4, 4))
        validate_local_kinematics(self._fk, self._jacobian, state['q'], reported)
        self.initial_q = state['q'].copy()
        self.last_state = state
        return state

    def _idle_check(self):
        s, r = self.sdk, self.robot
        if _sdk_call(r, 'operationState') != s.OperationState.idle:
            raise RuntimeError('Robot must be idle before this driver takes control')
        if _sdk_call(r, 'powerState') != s.PowerState.on:
            raise RuntimeError('Robot must be explicitly powered by the operator; no automatic power change')
        if _sdk_call(r, 'operateMode') != s.OperateMode.automatic:
            raise RuntimeError('Automatic mode must be selected by the operator before control')
        if np.max(np.abs(_array(_sdk_call(r, 'jointVel'), (7,), 'joint velocity'))) > .01:
            raise RuntimeError('Robot must be stationary before control')

    def _fk(self, q):
        return _pose(np.asarray(self.model.getCartPose(list(q))).reshape(4, 4), 'SDK flange FK')

    def _jacobian(self, q):
        return _array(np.asarray(self.model.jacobian(list(q))).reshape(6, 7), (6, 7), 'SDK Jacobian')

    def forward_tcp(self, q):
        return self._fk(q) @ np.asarray(self.arm['flange_T_tcp'])

    def _queried_state(self):
        q = _array(_sdk_call(self.robot, 'jointPos'), (7,), 'q')
        dq = _array(_sdk_call(self.robot, 'jointVel'), (7,), 'dq')
        return self._state(q, dq, time.monotonic_ns())

    def _state(self, q, dq, stamp):
        if np.any(q < self.bounds[:, 0]) or np.any(q > self.bounds[:, 1]):
            raise RuntimeError('Measured joints outside controller soft limits')
        flange = self._fk(q)
        tcp = flange @ np.asarray(self.arm['flange_T_tcp'])
        if (np.any(tcp[:3, 3] < self.arm['workspace_low'])
                or np.any(tcp[:3, 3] > self.arm['workspace_high'])):
            raise RuntimeError('Measured TCP outside reviewed workspace')
        jac = self._jacobian(q)
        twist = jac @ dq
        twist[:3] += np.cross(twist[3:], tcp[:3, 3] - flange[:3, 3])
        return dict(q=q, dq=dq, tcp_pose=tcp, tcp_twist=twist,
                    received_monotonic_ns=stamp, timing_basis='host_receipt',
                    pose_source='validated_sdk_fk', robot_model=self.arm['expected_model'],
                    sdk=self.sdk_info, wrench=None, wrench_valid=False,
                    joint_limits=self.bounds.copy(), simulated=False)

    def start(self):
        self._idle_check()
        q = _array(_sdk_call(self.robot, 'jointPos'), (7,), 'startup q')
        if np.max(np.abs(q - self.initial_q)) > .003:
            raise RuntimeError('Robot moved after preparation; prepare again')
        s, r = self.sdk, self.robot
        _sdk_call(r, 'setMotionControlMode', s.MotionControlMode.RtCommandMode)
        self.rt = r.getRtMotionController()
        period = 1. / self.config['servo_hz']
        _sdk_call(self.rt, 'setServoJoint', period, period, 0.)
        self.servo = True
        self.receiving = True
        r.startReceiveRobotState(timedelta(milliseconds=8),
                                [s.RtSupportedFields.jointPos_m, s.RtSupportedFields.jointVel_m])
        self.last_state = None
        self.observe()

    def begin(self):
        self.started = True
        self.rt.startMove(self.sdk.RtControllerMode.jointPosition)

    def observe(self):
        if not self.receiving:
            self.last_state = self._queried_state()
            return self.last_state
        if self.rt.hasMotionError():
            raise RuntimeError('AR realtime motion error')
        r, s = self.robot, self.sdk
        fresh = False
        begin = time.monotonic()
        for _ in range(32):
            if not r.updateRobotState(timedelta(0)):
                break
            fresh = True
            if time.monotonic() - begin > self.config['feedback_timeout_s']:
                raise RuntimeError('SDK feedback queue cannot be drained within budget')
        else:
            raise RuntimeError('SDK feedback backlog; refusing stale state')
        if fresh:
            values = []
            for field in (s.RtSupportedFields.jointPos_m, s.RtSupportedFields.jointVel_m):
                output = s.PyTypeVectorDouble()
                if r.getStateData(field, output, 7) != 0:
                    raise RuntimeError('SDK state field unavailable')
                values.append(_array(output.content(), (7,), field))
            self.last_state = self._state(*values, time.monotonic_ns())
        if self.last_state is None:
            if not r.updateRobotState(timedelta(milliseconds=50)):
                raise RuntimeError('No realtime startup feedback')
            values = []
            for field in (s.RtSupportedFields.jointPos_m, s.RtSupportedFields.jointVel_m):
                output = s.PyTypeVectorDouble()
                if r.getStateData(field, output, 7) != 0:
                    raise RuntimeError('SDK startup state unavailable')
                values.append(_array(output.content(), (7,), field))
            self.last_state = self._state(*values, time.monotonic_ns())
        age = (time.monotonic_ns() - self.last_state['received_monotonic_ns']) / 1e9
        if not 0 <= age <= self.config['feedback_timeout_s']:
            raise RuntimeError('Stale SDK feedback')
        return self.last_state

    def inverse(self, tcp_pose, seed):
        """Damped local iterative IK seeded at the current reference, no elbow guess."""
        target = _pose(tcp_pose) @ np.linalg.inv(np.asarray(self.arm['flange_T_tcp']))
        q = _array(seed, (7,), 'IK seed').copy()
        for _ in range(12):
            current = self._fk(q)
            error = np.r_[target[:3, 3] - current[:3, 3],
                          Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()]
            if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                return q
            jac = self._jacobian(q)
            delta = jac.T @ np.linalg.solve(jac @ jac.T + .001**2 * np.eye(6), error)
            maximum = np.max(np.abs(delta))
            if maximum > .02:
                delta *= .02 / maximum
            q += delta
            if np.any(q < self.bounds[:, 0]) or np.any(q > self.bounds[:, 1]):
                raise RuntimeError('IK would violate soft joint limits')
        raise RuntimeError('Continuous IK failed to converge; stopped without a fallback target')

    def send(self, q):
        command = self.sdk.JointPosition()
        command.joints = list(_array(q, (7,), 'ServoJ target'))
        self.rt.sendCommand(command)

    def stop(self):
        if self.rt is not None and self.started:
            self.rt.stopMove()
            self.started = False
        if self.rt is not None and self.servo:
            self.rt.stopServoJoint()
            self.servo = False
        if self.receiving:
            self.robot.stopReceiveRobotState()
            self.receiving = False
        if self.robot is not None:
            deadline = time.monotonic() + 2.
            while np.max(np.abs(_array(_sdk_call(self.robot, 'jointVel'), (7,), 'stop dq'))) > .01:
                if time.monotonic() > deadline:
                    raise RuntimeError('Robot stopped state was not confirmed')
                time.sleep(.02)
        # Intentionally leave power, load and operator mode unchanged.

    def close(self):
        try:
            self.stop()
        finally:
            if self.robot is not None:
                _sdk_call(self.robot, 'disconnectFromRobot')
                self.robot = None


def _publish(channel, state):
    """Telemetry is an explicitly latest-value channel, not the episode journal."""
    try:
        channel.put_nowait(state)
    except queue.Full:
        try:
            channel.get_nowait()
        except queue.Empty:
            pass
        try:
            channel.put_nowait(state)
        except queue.Full:
            pass


def _arm_worker(name, config, factory, pipe, telemetry, stopping, running):
    adapter = None
    active = False
    try:
        adapter = factory(name, config)
        state = adapter.prepare()
        pipe.send(('prepared', state))
        while not stopping.is_set():
            if pipe.poll(.02):
                request = pipe.recv()
                if request['kind'] != 'start':
                    raise RuntimeError('Only explicit start is allowed before arming')
                adapter.start()
                state = adapter.observe()
                pipe.send(('started', state))
                active = True
                break
        while active and not running.wait(.01):
            if stopping.is_set():
                return
        if not active or stopping.is_set():
            return
        adapter.begin()
        state = adapter.observe()
        period = 1. / config['servo_hz']
        reference = _pose(state['tcp_pose']).copy()
        q_reference = _array(state['q'], (7,), 'q').copy()
        velocity = np.zeros(7)
        target_q = q_reference.copy()
        epoch, sequence, source = -1, -1, 'hold'
        startup_held = False
        last_command = time.monotonic()
        deadline = last_command
        while not stopping.is_set():
            if stopping.wait(max(0., deadline - time.monotonic())):
                break
            now = time.monotonic()
            if now - deadline > config['max_lateness_s']:
                raise RuntimeError('Servo scheduler missed deadline; no catch-up sends')
            if now - last_command > config['command_timeout_s']:
                raise RuntimeError('Policy command watchdog expired')
            state = adapter.observe()
            stamp = int(state['received_monotonic_ns'])
            if not 0 <= (time.monotonic_ns() - stamp) / 1e9 <= config['feedback_timeout_s']:
                raise RuntimeError('Stale/future arm feedback')
            new = None
            if pipe.poll():
                new = pipe.recv()
                if new['kind'] != 'command' or new['sequence'] <= sequence or new['epoch'] < epoch:
                    raise RuntimeError('Out-of-order command or control epoch')
                if new['epoch'] == epoch and new['source'] != source and not startup_held:
                    raise RuntimeError('Control source changed without a new epoch')
                age = (time.monotonic_ns() - new['requested_monotonic_ns']) / 1e9
                if not 0 <= age < config['dispatch_timeout_s']:
                    raise RuntimeError('Stale command before dispatch')
                reference = target_pose(reference, state['tcp_pose'], new['action'],
                                        config['arms'][name], config,
                                        reset_reference=new['epoch'] != epoch or startup_held)
                # Cancel the old pose goal on takeover/zero, without an old queue.
                target_q = _array(adapter.inverse(reference, q_reference), (7,), 'IK result')
                if np.max(np.abs(target_q - state['q'])) > config['max_joint_step']:
                    raise RuntimeError('IK target exceeds measured joint bound')
                sequence, epoch, source = new['sequence'], new['epoch'], new['source']
                startup_held = new.get('startup_hold', False)
                last_command = now
            candidate_q, candidate_velocity = joint_reference_step(q_reference, velocity, target_q, period,
                config['max_joint_speed'], config['max_joint_acceleration'])
            bounds = _array(state['joint_limits'], (7, 2), 'joint limits')
            if np.any(candidate_q < bounds[:, 0]) or np.any(candidate_q > bounds[:, 1]):
                raise RuntimeError('Smoothed target exceeds controller joint limits')
            if np.max(np.abs(candidate_q - state['q'])) > config['max_joint_step']:
                raise RuntimeError('Servo joint tracking bound exceeded')
            # Joint interpolation need not trace a straight Cartesian path.
            _check_tcp_target(_pose(adapter.forward_tcp(candidate_q)), _pose(state['tcp_pose']),
                              config['arms'][name], config)
            # observe/IK/FK can block. Do not send after a peer stop, deadline or
            # newer control epoch arrived while calculating this candidate.
            if stopping.is_set():
                break
            checked_ns = time.monotonic_ns()
            if checked_ns / 1e9 - last_command > config['command_timeout_s']:
                raise RuntimeError('Policy command watchdog expired before send')
            if not 0 <= (checked_ns - stamp) / 1e9 <= config['feedback_timeout_s']:
                raise RuntimeError('Stale/future arm feedback before send')
            if new is not None and not 0 <= (checked_ns - new['requested_monotonic_ns']) / 1e9 < config['dispatch_timeout_s']:
                raise RuntimeError('Stale command before SDK send')
            if checked_ns / 1e9 - deadline > config['max_lateness_s']:
                raise RuntimeError('Servo calculation missed send deadline')
            if pipe.poll():
                if new is not None:
                    raise RuntimeError('Another command queued before pending dispatch')
                # One command arrived after this tick's initial poll. Consume
                # it first; neither limiter state nor old target was sent.
                continue
            if stopping.is_set():
                break
            sent = time.monotonic_ns()
            adapter.send(candidate_q)
            dispatched = time.monotonic_ns()
            if (dispatched - sent) / 1e9 > period + config['max_lateness_s']:
                raise RuntimeError('SDK send blocked beyond the servo budget')
            q_reference, velocity = candidate_q, candidate_velocity
            state = dict(state, reference_pose=reference.copy(),
                         joint_reference=q_reference.copy(), reference_velocity=velocity.copy(),
                         active_sequence=sequence, epoch=epoch, source=source,
                         servo_sent_monotonic_ns=sent, servo_returned_monotonic_ns=dispatched)
            _publish(telemetry, state)
            if new is not None:
                pipe.send(('dispatched', dict(sequence=sequence, epoch=epoch, control_epoch=epoch, source=source,
                    requested_monotonic_ns=new['requested_monotonic_ns'],
                    sent_monotonic_ns=sent, dispatched_monotonic_ns=dispatched,
                    action=list(new['action']), joint_target=q_reference.tolist(),
                    reference_pose=reference.tolist(), dispatched_to_sdk=True,
                    controller_acknowledged=False, motion_complete=False,
                    sent_to_robot=not adapter.simulated)))
            deadline += period
    except BaseException as error:
        stopping.set()
        try:
            pipe.send(('error', f'{name}: {type(error).__name__}: {error}'))
        except (BrokenPipeError, EOFError, OSError):
            pass
    finally:
        errors = []
        if adapter is not None:
            for method in ('stop', 'close'):
                try:
                    getattr(adapter, method)()
                except BaseException as error:
                    errors.append(f'{method}: {error}')
        try:
            pipe.send(('closed', {'confirmed': not errors, 'errors': errors}))
        except (BrokenPipeError, EOFError, OSError):
            pass
        pipe.close()


class DualArmDriver:
    """Two persistent SDK workers; one outstanding command with bounded wait.

    Call methods from one thread. A source change must increment ``epoch``.
    stop()/close() request both workers to stop and report unconfirmed stops.
    Call prepare() again after stop before starting a new session.
    """

    def __init__(self, config, *, execute=False, adapter_factory=None):
        self.config = validate_driver_config(config)
        self.execute = execute
        self.factory = adapter_factory or RokaeSDKArm
        self.real = adapter_factory is None or adapter_factory is RokaeSDKArm
        self.ctx = mp.get_context('spawn')
        self.processes, self.pipes, self.telemetry = {}, {}, {}
        self.latest, self.messages = {}, {}
        self.active = False
        self.sequence = 0
        self.lock = threading.Lock()
        self.stopping = self.running = None
        self.last_receipts = None
        self.endpoint_locks = None
        self.stop_unconfirmed = False
        self._initial_hold = False

    def _pump(self):
        for name, pipe in self.pipes.items():
            while pipe.poll():
                try:
                    kind, value = pipe.recv()
                except (EOFError, OSError):
                    break
                self.messages.setdefault(kind, {})[name] = value
                if kind == 'error':
                    self.stopping.set()
            channel = self.telemetry[name]
            while True:
                try:
                    self.latest[name] = channel.get_nowait()
                except queue.Empty:
                    break

    def _wait(self, kind, timeout):
        deadline = time.monotonic() + timeout
        while True:
            self._pump()
            if self.messages.get('error'):
                raise RuntimeError(str(self.messages['error']))
            values = self.messages.get(kind, {})
            if set(values) == set(ARMS):
                return self.messages.pop(kind)
            if any(not p.is_alive() for p in self.processes.values()):
                self._pump()
                raise RuntimeError('An arm worker exited; both arms stop, inspect worker errors')
            if time.monotonic() > deadline:
                self.stopping.set()
                raise TimeoutError(f'Timed out waiting for both arms: {kind}; stop state unconfirmed')
            time.sleep(.001)

    def prepare(self):
        if self.processes:
            raise RuntimeError('Driver already prepared; close it before preparing again')
        if self.stop_unconfirmed:
            raise RuntimeError('Previous hardware stop unconfirmed; inspect hardware before a new session')
        if self.real and (not self.execute or self.config.get('reviewed') is not True):
            raise ValueError('Real connection requires execute=True and reviewed driver configuration')
        if self.real:
            validate_driver_config(self.config, live=True)
            hosts = [os.environ.get(self.config['arms'][name]['host_env']) for name in ARMS]
            if not all(hosts) or len(set(hosts)) != 2:
                raise ValueError('Two distinct robot endpoint environment variables are required')
            self.endpoint_locks = EndpointLocks(hosts)
        self.stopping, self.running = self.ctx.Event(), self.ctx.Event()
        self.messages, self.latest = {}, {}
        self.last_receipts = None
        try:
            for name in ARMS:
                parent, child = self.ctx.Pipe()
                channel = self.ctx.Queue(maxsize=2)
                process = self.ctx.Process(target=_arm_worker,
                    args=(name, self.config, self.factory, child, channel, self.stopping, self.running),
                    name='luoshi-' + name, daemon=True)
                process.start()
                child.close()
                self.processes[name], self.pipes[name], self.telemetry[name] = process, parent, channel
            self.latest = self._wait('prepared', self.config['startup_timeout_s'])
            self._separation(self.latest)
            return self.latest.copy()
        except BaseException:
            self.close()
            raise

    def start(self):
        if self.processes and self.stopping.is_set():
            self.close()
            self.prepare()
        if not self.processes or self.active or self.stopping.is_set():
            raise RuntimeError('Prepare two inactive healthy workers before start')
        try:
            for pipe in self.pipes.values():
                pipe.send({'kind': 'start'})
            self.latest = self._wait('started', self.config['startup_timeout_s'])
            self._separation(self.latest)
            self.active = True
            self.running.set()
            self._initial_hold = True
            return self.command(np.zeros(12), source='hold', epoch=0)
        except BaseException:
            self.stop()
            raise
        finally:
            self._initial_hold = False

    def _separation(self, states):
        world = []
        for name in ARMS:
            pose = _pose(states[name]['tcp_pose'])
            world.append((np.asarray(self.config['arms'][name]['world_T_base']) @ pose)[:3, 3])
        if np.linalg.norm(world[0] - world[1]) < self.config['min_tcp_separation']:
            raise RuntimeError('TCP separation below reviewed minimum; this is not full-body collision checking')

    def observe(self):
        if not self.active:
            raise RuntimeError('Live observation requires an active session')
        deadline = time.monotonic() + self.config['feedback_timeout_s']
        while True:
            self._pump()
            if self.messages.get('error') or self.stopping.is_set():
                raise RuntimeError(f'Arm driver stopped: {self.messages.get("error", {})}')
            now_ns = time.monotonic_ns()
            if any(state['received_monotonic_ns'] > now_ns for state in self.latest.values()):
                self.stopping.set()
                raise RuntimeError('Arm feedback has a future timestamp')
            fresh = all((now_ns - self.latest[name]['received_monotonic_ns']) / 1e9
                        <= self.config['feedback_timeout_s'] for name in ARMS)
            causal = not self.last_receipts or all(
                self.latest[name].get('active_sequence', -1) >= self.last_receipts[name]['sequence']
                and self.latest[name]['received_monotonic_ns'] >= self.last_receipts[name]['dispatched_monotonic_ns']
                for name in ARMS)
            if fresh and causal:
                break
            if time.monotonic() > deadline:
                self.stopping.set()
                raise RuntimeError('No fresh dual-arm observation after command dispatch')
            time.sleep(.001)
        now = time.monotonic_ns()
        stamps = []
        for name in ARMS:
            state = self.latest[name]
            stamps.append(int(state['received_monotonic_ns']))
            if not 0 <= (now - stamps[-1]) / 1e9 <= self.config['feedback_timeout_s']:
                self.stopping.set()
                raise RuntimeError('Stale/future dual-arm feedback')
        if (max(stamps) - min(stamps)) / 1e9 > self.config['max_state_skew_s']:
            self.stopping.set()
            raise RuntimeError('Dual-arm feedback skew exceeds reviewed limit')
        self._separation(self.latest)
        return {name: dict(value) for name, value in self.latest.items()}

    def command(self, action, *, source='human', epoch=0):
        if not self.lock.acquire(blocking=False):
            raise RuntimeError('Only one command may be outstanding; old targets must not queue')
        try:
            if not self.active or self.stopping.is_set():
                raise RuntimeError('Driver is not active')
            action = _array(action, (12,), 'dual-arm action')
            if np.any(np.abs(action) > 1.) or source not in ('human', 'policy', 'hold'):
                raise ValueError('Invalid normalized action/source')
            if type(epoch) is not int or epoch < 0:
                raise ValueError('epoch must be a nonnegative integer')
            self.observe()
            self.sequence += 1
            stamp = time.monotonic_ns()
            projected = {}
            for index, name in enumerate(ARMS):
                state = self.latest[name]
                target = target_pose(state.get('reference_pose', state['tcp_pose']), state['tcp_pose'],
                    action[6*index:6*index+6], self.config['arms'][name], self.config,
                    reset_reference=epoch != state.get('epoch', -1))
                projected[name] = {'tcp_pose': target}
            self._separation(projected)
            self.messages.pop('dispatched', None)
            for index, name in enumerate(ARMS):
                self.pipes[name].send(dict(kind='command', sequence=self.sequence, epoch=epoch,
                    source=source, requested_monotonic_ns=stamp, startup_hold=self._initial_hold,
                    action=action[6*index:6*index+6].tolist()))
            receipts = self._wait('dispatched', self.config['dispatch_timeout_s'])
            if any(r['sequence'] != self.sequence or r['epoch'] != epoch for r in receipts.values()):
                raise RuntimeError('Arm dispatch receipt does not match command')
            self.last_receipts = receipts
            return dict(sequence=self.sequence, accepted_sequence=self.sequence, accepted=True,
                        accepted_basis='both_sdk_send_calls_returned',
                        requested_monotonic_ns=stamp,
                        sent_monotonic_ns=min(r['sent_monotonic_ns'] for r in receipts.values()),
                        accepted_monotonic_ns=max(r['dispatched_monotonic_ns'] for r in receipts.values()),
                        sent_to_robot=all(r['sent_to_robot'] for r in receipts.values()),
                        action=action.tolist(), source=source, control_epoch=epoch,
                        controller_acknowledged=False, motion_complete=False, arms=receipts)
        except BaseException:
            if self.stopping is not None:
                self.stopping.set()
            raise
        finally:
            self.lock.release()

    def hold(self, *, epoch):
        return self.command(np.zeros(12), source='hold', epoch=epoch)

    def stop(self):
        self.active = False
        if self.stopping is None:
            return
        self.stopping.set()
        deadline = time.monotonic() + self.config['shutdown_timeout_s']
        while any(p.is_alive() for p in self.processes.values()) and time.monotonic() < deadline:
            self._pump()
            for process in self.processes.values():
                process.join(timeout=.01)
        self._pump()
        unconfirmed = [name for name, p in self.processes.items()
                       if p.is_alive() or not self.messages.get('closed', {}).get(name, {}).get('confirmed')]
        if unconfirmed or self.stop_unconfirmed:
            self.stop_unconfirmed = True
            if self.endpoint_locks is not None:
                self.endpoint_locks.mark_unconfirmed()
            raise RuntimeError('Hardware stop not confirmed for: ' + (', '.join(unconfirmed) or 'previous session'))
        if self.endpoint_locks is not None:
            self.endpoint_locks.close()
            self.endpoint_locks = None

    def close(self):
        error = None
        try:
            self.stop()
        except BaseException as exc:
            error = exc
        finally:
            for process in self.processes.values():
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1.)
            for pipe in self.pipes.values():
                pipe.close()
            for channel in self.telemetry.values():
                channel.cancel_join_thread()
                channel.close()
            self.processes, self.pipes, self.telemetry = {}, {}, {}
        if error is not None:
            raise error

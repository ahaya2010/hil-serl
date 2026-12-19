"""ROKAE AR5, xCore 0.7.1.ar_6. No implicit connections or power changes.

The SDK and its Cartesian callback run in a separate interpreter. Robot state
and force RPC times are *host* times. Never replace failed feedback with zeros.
"""

import argparse
from contextlib import contextmanager
from datetime import timedelta
import fcntl
import hashlib
import json
from multiprocessing.connection import Connection, Pipe
import os
import signal
from pathlib import Path
import subprocess
import sys
from threading import Event
import time

import numpy as np
from scipy.spatial.transform import Rotation

from .data import LIVE_SCALE
from .safety import goal_region, motion_block

SDK_VERSION = "0.7.1.ar_6.a"
TEMPLATE = {
    "reviewed": False,
    "model": None,
    "robot_id_sha256": None,
    "flange_T_tcp": None,
    "payload": None,  # kg, three CoG coordinates (m), three inertias (kg m²)
    "unloaded_bias": None,  # flange [N, Nm], from a separate free-space reading
    "workspace_low": None,
    "workspace_high": None,
    "stiffness": [1200, 1200, 1200, 40, 40, 40],
    "admittance_m_per_n": 0.0,
    "max_joint_speed_rad_s": 0.5,
    "max_force_n": 10.0,
    "max_torque_nm": 1.0,
}


def _array(value, shape, name):
    a = np.asarray(value, dtype=float)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}, expected finite {shape}")
    return a


def _pose(values):
    pose = _array(values, (4, 4), "pose")
    rotation = pose[:3, :3]
    if (not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5)
            or np.linalg.det(rotation) < 0):
        raise ValueError("Invalid rigid transform")
    return pose


def _check_config(config, *, live=True):
    if config["reviewed"] is not True or (live and os.environ.get("ROKAE_ARMED") != "YES"):
        raise RuntimeError("Live control requires reviewed configuration and ROKAE_ARMED=YES")
    if not config["model"] or len(config["robot_id_sha256"] or "") != 64:
        raise ValueError("Controller identity required")
    _pose(config["flange_T_tcp"])
    if _array(config["payload"], (7,), "payload")[0] <= 0:
        raise ValueError("Expected a nonzero payload")
    low = _array(config["workspace_low"], (3,), "workspace_low")
    high = _array(config["workspace_high"], (3,), "workspace_high")
    if np.any(low >= high):
        raise ValueError("Empty workspace")
    stiffness = _array(config["stiffness"], (6,), "stiffness")
    if (stiffness <= 0).any() or (stiffness > [3000] * 3 + [300] * 3).any():
        raise ValueError("Invalid Cartesian impedance")
    speed = config["max_joint_speed_rad_s"]
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("Invalid joint speed limit")
    if config["admittance_m_per_n"] != 0:
        raise ValueError("Live control only supports native Cartesian impedance")
    bias = _array(config["unloaded_bias"], (6,), "unloaded_bias")
    for key, part in (("max_force_n", bias[:3]), ("max_torque_nm", bias[3:])):
        limit = config[key]
        if not np.isfinite(limit) or limit <= 0 or np.linalg.norm(part) >= limit / 2:
            raise ValueError(f"Invalid {key} or excessive unloaded bias")


def _call(method, *args):
    ec = {}
    value = method(*args, ec)
    if ec.get("ec") != 0:
        raise RuntimeError(f"xCore {method.__name__} failed: {ec.get('ec')}")
    return value


def _load_sdk():
    root = Path(os.environ["ROKAE_SDK_ROOT"]).expanduser().resolve(strict=True)
    sys.path.insert(0, str(root))
    try:
        from Release.linux import xCoreSDK_python as sdk
    finally:
        sys.path.pop(0)
    if (Path(sdk.__file__).resolve().parent != root / "Release" / "linux"
            or sdk.BaseRobot.sdkVersion() != SDK_VERSION):
        raise RuntimeError("Unexpected xCore SDK path or version")
    return sdk


@contextmanager
def _connection():
    host = os.environ["LUOSHI_ARM_LEFT_HOST"]
    local = os.environ["LUOSHI_LOCAL_HOST"]
    if not host or not local or host == local:
        raise ValueError("Set separate arm and local interface addresses")
    token = hashlib.sha256(host.encode()).hexdigest()[:24]
    # Share the lock name with the previous acquisition process on this host.
    with open(f"/tmp/luoshi-capture-{token}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sdk = _load_sdk()
        robot = sdk.ArRobot()
        robot.connectToRobot(host, local)
        try:
            yield sdk, robot
        finally:
            _call(robot.disconnectFromRobot)


def _stationary(sdk, robot):
    dq = _array(_call(robot.jointVel), (7,), "joint velocity")
    return (np.max(np.abs(dq)) < 0.01
            and _call(robot.operationState) == sdk.OperationState.idle)


def _transform(sdk, frame):
    values = sdk.utility.postureToTransArray(list(frame.trans) + list(frame.rpy))
    return _pose(np.array(values).reshape(4, 4))


def _identity(sdk, robot):
    info = _call(robot.robotInfo)
    if info.joint_num != 7 or not info.id:
        raise RuntimeError("Expected a seven-axis controller with a unique ID")
    tools = _call(robot.toolset)
    load = tools.load
    return {
        "model": info.type,
        "robot_id_sha256": hashlib.sha256(info.id.encode()).hexdigest(),
        "flange_T_tcp": _transform(sdk, tools.end).tolist(),
        "payload": [load.mass, *load.cog, *load.inertia],
    }, load


def _measure(sdk, force):
    vectors = [sdk.PyTypeVectorDouble() for _ in range(4)]
    request = time.monotonic_ns()
    _call(force.getEndTorque, sdk.FrameType.flange, *vectors)
    receipt = time.monotonic_ns()
    # Native argument order ends with torque, force. The wire format is F, M.
    tau, external, moment, newtons = [
        _array(v.get(), (n,), name) for v, n, name in
        zip(vectors, (7, 7, 3, 3), ("tau", "tau_ext", "moment", "force"))
    ]
    return request, receipt, np.concatenate((newtons, moment)), tau, external


def tcp_wrench(raw, bias, flange_T_tcp):
    """Shift the moment origin to TCP, then express both vectors in TCP axes."""
    corrected = raw - bias
    rotation, lever = flange_T_tcp[:3, :3], flange_T_tcp[:3, 3]
    force = corrected[:3]
    moment = corrected[3:] - np.cross(lever, force)
    return np.concatenate((rotation.T @ force, rotation.T @ moment))


def _inspect():
    """Operator-requested static measurement, no RT or controller writes."""
    with _connection() as (sdk, robot):
        if not _stationary(sdk, robot):
            raise RuntimeError("Inspection requires an idle, stationary arm")
        identity, _ = _identity(sdk, robot)
        fc = robot.forceControl()
        samples = []
        for _ in range(50):
            samples.append(_measure(sdk, fc))
            time.sleep(0.02)
        if not _stationary(sdk, robot):
            raise RuntimeError("Arm moved during inspection")
        values = np.stack([row[2] for row in samples])
        flange = _call(robot.cartPosture, sdk.CoordinateType.flangeInBase)
        return {
            **identity,
            "tcp_in_base": (_transform(sdk, flange) @ identity["flange_T_tcp"]).tolist(),
            "flange_mean": values.mean(axis=0).tolist(),
            "flange_std": values.std(axis=0).tolist(),
            "max_rpc_ms": max(row[1] - row[0] for row in samples) / 1e6,
            "power_state": str(_call(robot.powerState)),
        }


def _inside(config, pose):
    xyz = pose[:3, 3]
    if np.any(xyz < config["workspace_low"]) or np.any(xyz > config["workspace_high"]):
        raise RuntimeError("TCP outside reviewed base-frame workspace")


def _tracking(reference, measured):
    # Frobenius distance of two rotations equals 2 sqrt(2) sin(angle/2).
    if (np.linalg.norm(reference[:3, 3] - measured[:3, 3]) > 0.004
            or np.linalg.norm(reference[:3, :3] - measured[:3, :3]) > 0.04242):
        raise RuntimeError("Cartesian reference error exceeded 4 mm or 0.03 rad")


def _trajectory(config, start, measured, delta):
    """100 nominal 1 ms frames, smooth and absolute, no queued future actions."""
    delta = _array(delta, (6,), "action")
    if np.any(np.abs(delta) > LIVE_SCALE + 1e-9):
        raise ValueError("Action exceeds per-axis 0.8 mm / 0.004 rad")
    target = measured.copy()
    target[:3, 3] += measured[:3, :3] @ delta[:3]
    target[:3, :3] = measured[:3, :3] @ Rotation.from_rotvec(delta[3:]).as_matrix()
    _inside(config, target)
    _tracking(start, measured)
    _tracking(target, measured)
    # A lagging or deflected arm must not cause a large reference slew.
    _tracking(start, target)
    phase = np.linspace(0.01, 1.0, 100)[:, None]
    blend = phase**2 * (3 - 2 * phase)
    path = np.tile(start, (100, 1, 1))
    path[:, :3, 3] += blend * (target[:3, 3] - start[:3, 3])
    rotvec = Rotation.from_matrix(start[:3, :3].T @ target[:3, :3]).as_rotvec()
    path[:, :3, :3] = start[:3, :3] @ Rotation.from_rotvec(blend * rotvec).as_matrix()
    return iter(path)


class _Driver:
    """Only the native RT callback writes CartesianPosition after startMove."""

    def __init__(self, config, sdk, robot):
        self.config, self.sdk, self.robot = config, sdk, robot
        self.seat = _pose(config["base_T_seated"])
        self.start_region = {"insert": "extract", "extract": "insert"}[config["task"]]
        self.tcp = _pose(config["flange_T_tcp"])
        self.bias = _array(config["unloaded_bias"], (6,), "unloaded_bias")
        self.wrench_rows = []
        self.mode = self.receiving = self.moving = self.loop = False
        self.stop = False
        self.finished = Event()
        self.fault = None
        self.state = self.force_row = self.previous = None
        self.path = iter(())
        self.last_tick = self.last_command = None
        self.identical_samples = 0

    def _ready(self):
        sdk, robot = self.sdk, self.robot
        if (not _stationary(sdk, robot)
                or _call(robot.powerState) != sdk.PowerState.on
                or _call(robot.operateMode) != sdk.OperateMode.automatic):
            raise RuntimeError("Operator must prepare idle, powered, automatic arm")

    def start(self):
        sdk, robot = self.sdk, self.robot
        self._ready()
        identity, load = _identity(sdk, robot)
        for key in ("model", "robot_id_sha256"):
            if identity[key] != self.config[key]:
                raise RuntimeError(f"Wrong controller {key}")
        for key in ("payload", "flange_T_tcp"):
            if not np.allclose(identity[key], self.config[key], atol=1e-7, rtol=1e-6):
                raise RuntimeError(f"Controller {key} differs from calibration")
        limits = sdk.PyTypeVectorArrayDouble2()
        if not _call(robot.getSoftLimit, limits):
            raise RuntimeError("Controller soft limits are disabled")
        self.bounds = _array(limits.get(), (7, 2), "soft limits")
        self._joints(_array(_call(robot.jointPos), (7,), "initial joint position"))
        flange = _call(robot.cartPosture, sdk.CoordinateType.flangeInBase)
        self.initial = _transform(sdk, flange) @ self.tcp
        _inside(self.config, self.initial)
        if not goal_region(self.initial, self.seat, self.start_region, starting=True):
            raise RuntimeError("Wrong initial endpoint before RT mode")
        self.fc = robot.forceControl()
        # Qualify the signal before touching RT mode, also for extraction.
        # Never estimate bias here: the plug may already be under load.
        for _ in range(5):
            self._sample()
            time.sleep(0.02)
        self._ready()
        self.mode = True
        _call(robot.setMotionControlMode, sdk.MotionControlMode.RtCommandMode)
        self.rt = robot.getRtMotionController()
        frame = self.tcp.ravel().tolist()
        _call(self.rt.setEndEffectorFrame, frame)
        _call(self.rt.setLoad, load)
        _call(self.rt.setFcCoor, frame, sdk.FrameType.tool)
        _call(self.rt.setCartesianImpedance, list(self.config["stiffness"]))
        _call(self.rt.setCartesianImpedanceDesiredTorque, [0.0] * 6)
        _call(self.rt.setFilterFrequency, 20.0, 20.0, 20.0)
        self.fields = (sdk.RtSupportedFields.jointPos_m, sdk.RtSupportedFields.jointVel_m,
                       sdk.RtSupportedFields.tcpPose_m)
        robot.startReceiveRobotState(timedelta(milliseconds=8), list(self.fields))
        self.receiving = True
        deadline = time.monotonic() + 2
        while self.state is None:
            if time.monotonic() > deadline:
                raise TimeoutError("No measured TCP feedback before arming")
            self.poll()
            time.sleep(0.001)
        self.reference = self.state["pose"]
        if not goal_region(self.reference, self.seat, self.start_region, starting=True):
            raise RuntimeError("Wrong initial endpoint before RT start")
        if (np.linalg.norm(self.reference - self.initial) > 0.01
                or np.linalg.norm(self.reference[:3, 3] - self.initial[:3, 3]) > 0.001):
            raise RuntimeError("Initial RT feedback differs from configured TCP")
        if (np.max(np.abs(self.state["dq"])) > 0.01
                or _call(robot.powerState) != sdk.PowerState.on
                or _call(robot.operateMode) != sdk.OperateMode.automatic):
            raise RuntimeError("Motion or mode change before RT start")
        self.packet = sdk.CartesianPosition()
        self.packet.pos = self.reference.ravel().tolist()
        self.packet.elbow, self.packet.hasElbow = flange.elbow, flange.hasElbow
        self.packet.confData, self.packet.external = list(flange.confData), list(flange.external)
        self.rt.setControlLoopCar(self.callback)
        self.moving = True
        self.rt.startMove(sdk.RtControllerMode.cartesianImpedance)
        self.poll()
        self._fresh()
        self.last_command = time.monotonic_ns()  # Also bound a stall before the first action.
        self.loop = True
        self.rt.startLoop(False)
        deadline = time.monotonic() + 0.25
        while self.last_tick is None:
            if time.monotonic() > deadline:
                raise TimeoutError("No RT callback")
            self.poll()
            time.sleep(0.001)

    def _joints(self, q):
        if np.any(q <= self.bounds[:, 0] + 0.05) or np.any(q >= self.bounds[:, 1] - 0.05):
            raise RuntimeError("Joint within 0.05 rad of a controller soft limit")

    def _sample(self):
        begin, end, raw, tau, external = _measure(self.sdk, self.fc)
        wrench = tcp_wrench(raw, self.bias, self.tcp)
        row = (begin, end, raw, wrench, tau, external)
        self.wrench_rows.append(row)  # Also retain the sample that tripped a stop.
        if self.force_row is not None and np.array_equal(raw, self.force_row[2]):
            self.identical_samples += 1
            if self.identical_samples >= 4:
                raise RuntimeError("Repeated identical wrench readings")
        else:
            self.identical_samples = 0
        if end - begin > 20_000_000:
            raise RuntimeError("Slow force RPC")
        if (np.linalg.norm(wrench[:3]) >= self.config["max_force_n"]
                or np.linalg.norm(wrench[3:]) >= self.config["max_torque_nm"]):
            raise RuntimeError("TCP force or moment limit exceeded")
        self.force_row = row

    def _fresh(self):
        if self.fault:
            raise RuntimeError(self.fault)
        now = time.monotonic_ns()
        if (self.state is None or now - self.state["time_ns"] > 40_000_000
                or now - self.state["force_request_ns"] > 60_000_000):
            raise RuntimeError("Stale robot state or force")
        if self.last_command is not None and now - self.last_command > 250_000_000:
            raise TimeoutError("Command watchdog expired")
        if self.last_tick is not None and now - self.last_tick > 20_000_000:
            raise TimeoutError("RT callback gap exceeded 20 ms")

    def poll(self):
        if self.loop:
            self._fresh()
        if self.rt.hasMotionError():
            raise RuntimeError("xCore RT motion error")
        if time.monotonic_ns() - self.force_row[0] >= 20_000_000:
            self._sample()
        count = 0
        while self.robot.updateRobotState(timedelta(0)):
            count += 1
            if count > 8:
                raise RuntimeError("Robot feedback backlog")
        if not count:
            return
        stamp = time.monotonic_ns()
        fields = []
        for field, size in zip(self.fields, (7, 7, 16)):
            vector = self.sdk.PyTypeVectorDouble()
            if self.robot.getStateData(field, vector, size) != 0:
                raise RuntimeError(f"Missing measured {field}")
            fields.append(_array(vector.get(), (size,), field))
        q, dq, matrix = fields
        self._joints(q)
        if np.max(np.abs(dq)) > self.config["max_joint_speed_rad_s"]:
            raise RuntimeError("Joint speed exceeds reviewed limit")
        pose = _pose(matrix.reshape(4, 4))
        _inside(self.config, pose)
        if np.linalg.norm(pose[:3, :3] - self.initial[:3, :3]) > 0.36:
            raise RuntimeError("Tool rotated more than 15 degrees from start")
        previous = self.previous
        self.previous = (stamp, pose)
        if previous is None:
            return
        t0, old = previous
        dt = (stamp - t0) * 1e-9
        rotation = Rotation.from_matrix(pose[:3, :3] @ old[:3, :3].T).as_rotvec()
        velocity = np.concatenate((pose[:3, 3] - old[:3, 3], rotation)) / dt
        begin, end, raw, wrench, tau, ext = self.force_row
        self.state = dict(time_ns=stamp, wrench_ns=end, force_request_ns=begin,
                          raw_wrench=raw, wrench=wrench, tau=tau, tau_ext=ext,
                          pose=pose, velocity=velocity, q=q, dq=dq)

    def command(self, delta, sent_ns):
        self._fresh()
        if not 0 <= time.monotonic_ns() - sent_ns <= 40_000_000:
            raise RuntimeError("Late or future command")
        state = self.state
        delta = _array(delta, (6,), "action")
        reason = motion_block(state, self.seat, delta / LIVE_SCALE, self.config)
        if reason:
            raise RuntimeError("Driver rejected motion: " + reason)
        path = _trajectory(self.config, self.reference, state["pose"], delta)
        self._fresh()
        self.path = path
        self.last_command = sent_ns

    def callback(self):
        try:
            if not self.stop:
                self._fresh()
                self.last_tick = time.monotonic_ns()
                reference = next(self.path, self.reference)
                _tracking(reference, self.state["pose"])
                self.packet.pos = reference.ravel().tolist()
                self.reference = reference
                return self.packet
        except Exception as exc:
            self.fault = str(exc)
        self.packet.setFinished()
        self.finished.set()
        return self.packet

    def close(self):
        self.stop = True
        errors = []

        def attempt(method, *args):
            try:
                method(*args)
            except Exception as exc:
                errors.append(str(exc))

        if self.loop:
            self.finished.wait(0.25)
        if self.moving:
            attempt(self.rt.stopMove)
        if self.loop:
            attempt(self.rt.stopLoop)
        if self.receiving:
            attempt(self.robot.stopReceiveRobotState)
        if self.mode:
            attempt(_call, self.robot.setMotionControlMode, self.sdk.MotionControlMode.Idle)
            deadline = time.monotonic() + 2
            while not _stationary(self.sdk, self.robot):
                if time.monotonic() >= deadline:
                    errors.append("Idle stop not confirmed")
                    break
                time.sleep(0.02)
        if errors:
            raise RuntimeError("Stop unconfirmed: " + ", ".join(errors))


def _serve(pipe):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    driver = None
    problem = None
    try:
        config = pipe.recv()
        _check_config(config)
        with _connection() as (sdk, robot):
            driver = _Driver(config, sdk, robot)
            try:
                driver.start()
                pipe.send(("ready", None, driver.wrench_rows))
                driver.wrench_rows.clear()
                while True:
                    driver.poll()
                    if pipe.poll(0.001):
                        op, value, sent_ns = pipe.recv()
                        if op == "close":
                            break
                        if op == "command":
                            driver.command(value, sent_ns)
                        driver._fresh()
                        pipe.send(("ok", driver.state if op == "read" else None, driver.wrench_rows))
                        driver.wrench_rows.clear()
            finally:
                driver.close()
    except Exception as exc:
        problem = f"{type(exc).__name__}: {exc}"
    if not pipe.closed:
        pipe.send(("closed", problem, driver.wrench_rows if driver else []))


class Arm:
    """Synchronous acquisition, asynchronous target execution at 10 Hz."""

    def __init__(self, config):
        self.config = config
        self.worker = None
        self.wrench_log = []
        self.wrench_requested_ns = []

    def open(self):
        if self.worker is not None:
            raise RuntimeError("Already open")
        _check_config(self.config)
        self.wrench_log.clear()
        self.wrench_requested_ns.clear()
        self.pipe, child = Pipe()
        fd = child.fileno()
        with child:
            self.worker = subprocess.Popen(
                [sys.executable, "-m", "rokae_force.hardware", "--worker-fd", str(fd)],
                pass_fds=(fd,),
            )
        try:
            self.pipe.send(self.config)
            self._receive("ready", 15)
        except BaseException:
            self.close()
            raise

    def _receive(self, expected, timeout):
        if not self.pipe.poll(timeout):
            raise TimeoutError("No arm response. Verify physical stop at controller.")
        status, value, rows = self.pipe.recv()
        for begin, *row in rows:
            self.wrench_requested_ns.append(begin)
            self.wrench_log.append(tuple(row))
        if status == "closed":
            self.pipe.close()
            if value:
                raise RuntimeError(value)
        if status != expected:
            raise RuntimeError(f"Arm worker returned {status} during {expected}")
        return value

    def _request(self, op, value=None):
        if self.worker is None or self.pipe.closed:
            raise RuntimeError("Arm is not active")
        # A watchdog may have stopped the worker during a camera or policy stall.
        if not self.pipe.poll():
            try:
                self.pipe.send((op, value, time.monotonic_ns()))
            except BrokenPipeError:
                pass
        return self._receive("ok", 0.25)

    def read(self):
        return self._request("read")

    def command(self, delta):
        self._request("command", delta)

    def close(self):
        if self.worker is None:
            return
        try:
            if not self.pipe.closed:
                try:
                    self.pipe.send(("close", None, time.monotonic_ns()))
                except BrokenPipeError:
                    pass
                self._receive("closed", 5)
        finally:
            self.pipe.close()
            try:
                self.worker.wait(timeout=2)
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError("Hardware stop unconfirmed. Check physical stop.") from exc
            self.worker = None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--template", type=Path, help="write an unarmed calibration template")
    group.add_argument("--validate", type=Path, help="offline check of the reviewed calibration")
    group.add_argument("--inspect", action="store_true", help="read a stationary arm, no writes")
    group.add_argument("--check-sdk", action="store_true", help="load SDK without connecting")
    group.add_argument("--worker-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.template:
        with args.template.open("x") as stream:
            json.dump({"arm": TEMPLATE, "base_T_seated": None}, stream, indent=2)
            stream.write("\n")
    elif args.validate:
        config = json.loads(args.validate.read_text())
        _check_config(config["arm"], live=False)
        seat = _pose(config["base_T_seated"])
        _inside(config["arm"], seat)
        free = seat.copy()
        free[:3, 3] -= seat[:3, 2] * 0.015
        _inside(config["arm"], free)
        print("Reviewed configuration is structurally valid. No connection.")
    elif args.inspect:
        print(json.dumps(_inspect(), indent=2))
    elif args.check_sdk:
        sdk = _load_sdk()
        # Exercise the installed pybind types without constructing a robot.
        packet = sdk.CartesianPosition()
        packet.pos = np.eye(4).ravel().tolist()
        _pose(np.asarray(packet.pos).reshape(4, 4))
        packet.setFinished()
        _array(sdk.PyTypeVectorDouble([0.0] * 7).get(), (7,), "joint vector")
        _array(sdk.PyTypeVectorArrayDouble2([[-1.0, 1.0]] * 7).get(), (7, 2), "limits")
        for name in ("setCartesianImpedance", "setCartesianImpedanceDesiredTorque",
                     "setFcCoor", "setControlLoopCar", "startLoop", "stopLoop"):
            getattr(sdk.motioncontrolRT.PyRTmotioncontrol7, name)
        print(sdk.BaseRobot.sdkVersion(), sdk.RtControllerMode.cartesianImpedance,
              sdk.PyForceControl7.getEndTorque.__name__)
    else:
        with Connection(args.worker_fd) as pipe:
            _serve(pipe)


if __name__ == "__main__":
    main()

"""No robot connection. Exercise the SDK boundary and native callback contract."""

import hashlib
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from rokae_force import hardware as hw


@pytest.fixture
def cfg():
    return {
        **hw.TEMPLATE,
        "reviewed": True,
        "base_T_seated": np.eye(4).tolist(),
        "task": "extract",
        "model": "AR-test",
        "robot_id_sha256": hashlib.sha256(b"left").hexdigest(),
        "flange_T_tcp": np.eye(4).tolist(),
        "payload": [1.4, 0, 0, 0.09, 0, 0, 0],
        "unloaded_bias": [0, 0, 1, 0, 0, 0],
        "workspace_low": [-0.03] * 3,
        "workspace_high": [0.03] * 3,
    }


def test_arming_is_explicit(monkeypatch, cfg):
    monkeypatch.delenv("ROKAE_ARMED", raising=False)
    with pytest.raises(RuntimeError):
        hw.Arm(cfg).open()
    monkeypatch.setenv("ROKAE_ARMED", "YES")
    hw._check_config(cfg)
    for change in ({"reviewed": False}, {"unloaded_bias": None}, {"payload": [0] * 7},
                   {"workspace_high": [-1] * 3}, {"stiffness": [3100] * 6}):
        with pytest.raises((RuntimeError, ValueError)):
            hw._check_config(dict(cfg, **change))


def test_transform_handles_offset_rotation_and_tare():
    tcp = np.eye(4)
    tcp[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    tcp[2, 3] = 0.1
    # Two newtons along TCP X, applied 10 cm along flange Z.
    raw = np.array([0, 2, 1, -0.2, 0, 0.3])
    bias = np.array([0, 0, 1, 0, 0, 0])
    np.testing.assert_allclose(hw.tcp_wrench(raw, bias, tcp), [2, 0, 0, 0, 0, 0.3], atol=1e-8)


def test_live_step_is_limited_after_guard(cfg):
    with pytest.raises(ValueError, match="impedance"):
        hw._check_config(dict(cfg, admittance_m_per_n=0.00018), live=False)
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    delta = np.array([0, 0, 0.0008, 0, 0.004, 0])
    path = list(hw._trajectory(cfg, pose, pose, delta))
    assert len(path) == 100
    assert 0 < path[0][0, 3] < 1e-6
    assert path[-1][0, 3] == pytest.approx(0.0008)
    assert np.all(np.diff([p[0, 3] for p in path]) > 0)
    assert np.array_equal(pose[:3, 3], np.zeros(3))
    with pytest.raises(ValueError):
        hw._trajectory(cfg, pose, pose, 2 * delta)
    pose[0, 3] = 0.0295
    with pytest.raises(RuntimeError, match="workspace"):
        hw._trajectory(cfg, pose, pose, delta)


class Vector:
    def get(self):
        return self.value


class FakeRobot:
    def __init__(self):
        self.calls = []
        self.force = [0.0, 0.0, -2.0]
        self.sample = 0
        self.q = [0] * 7
        self.feedback = False
        self.rt_mode = None
        self.frame = NS(trans=[0] * 3, rpy=[0] * 3, elbow=0.0, hasElbow=True,
                        confData=[], external=[])
        self.constant = False
        self.error = 0

    def rpc(self, name, value=None):
        def method(*args):
            self.calls.append(name)
            args[-1]["ec"] = 0
            return value
        return method

    def configure(self):
        self.robotInfo = self.rpc("robotInfo", NS(joint_num=7, type="AR-test", id="left"))
        self.jointVel = self.rpc("jointVel", [0] * 7)
        self.jointPos = self.rpc("jointPos", self.q)
        self.powerState = self.rpc("powerState", "on")
        self.operationState = self.rpc("operationState", "idle")
        self.operateMode = self.rpc("operateMode", "auto")
        self.cartPosture = self.rpc("cartPosture", self.frame)
        load = NS(mass=1.4, cog=[0, 0, 0.09], inertia=[0] * 3)
        self.toolset = self.rpc("toolset", NS(end=self.frame, load=load))
        for name in ("setMotionControlMode", "setEndEffectorFrame", "setLoad", "setFcCoor",
                     "setCartesianImpedance", "setCartesianImpedanceDesiredTorque",
                     "setFilterFrequency"):
            setattr(self, name, self.rpc(name))
        self.forceControl = self.getRtMotionController = lambda: self
        self.hasMotionError = lambda: False
        self.startReceiveRobotState = lambda *args: self.calls.append("receive")
        self.stopReceiveRobotState = lambda: self.calls.append("stopReceive")
        self.stopMove = lambda: self.calls.append("stopMove")
        self.stopLoop = lambda: self.calls.append("stopLoop")

    def getSoftLimit(self, value, ec):
        value.value, ec["ec"] = [[-2, 2]] * 7, 0
        return True

    def getEndTorque(self, frame, tau, external, moment, force, ec):
        assert frame == "flange"
        if not self.constant:
            self.sample += 1
        tau.value, external.value = [3] * 7, [2] * 7
        moment.value, force.value = [0, self.sample * 0.001, 0], self.force
        ec["ec"] = self.error

    def updateRobotState(self, *_):
        self.feedback = not self.feedback
        return self.feedback

    def getStateData(self, field, v, n):
        v.value = np.eye(4).ravel() if n == 16 else self.q
        return 0

    def setControlLoopCar(self, callback):
        self.callback = callback

    def startMove(self, mode):
        self.rt_mode = mode

    def startLoop(self, blocking):
        assert blocking is False
        self.callback()


@pytest.fixture
def rig(monkeypatch, cfg):
    robot = FakeRobot()
    robot.configure()
    packet = NS(setFinished=Mock())
    sdk = NS(
        OperationState=NS(idle="idle"), PowerState=NS(on="on"), OperateMode=NS(automatic="auto"),
        CoordinateType=NS(flangeInBase="flange"), FrameType=NS(flange="flange", tool="tool"),
        MotionControlMode=NS(Idle="idle", RtCommandMode="RT"),
        RtControllerMode=NS(cartesianImpedance="impedance"),
        RtSupportedFields=NS(jointPos_m="q", jointVel_m="dq", tcpPose_m="tcp"),
        utility=NS(postureToTransArray=lambda _: np.eye(4).ravel()),
        PyTypeVectorArrayDouble2=Vector, PyTypeVectorDouble=Vector, CartesianPosition=lambda: packet,
    )
    # Advance a simulated monotonic clock instead of waiting on native callbacks.
    ticks = iter(range(0, 1_000_000_000, 200_000))
    monkeypatch.setattr(hw, "time", NS(monotonic_ns=lambda: next(ticks),
                                      monotonic=lambda: next(ticks) / 1e9, sleep=lambda _: None))
    return hw._Driver(cfg, sdk, robot), robot


def test_native_start_command_feedback_stop(rig):
    driver, robot = rig
    driver.start()
    assert robot.rt_mode == "impedance"
    assert "setCartesianImpedance" in robot.calls
    state = driver.state
    assert state["force_request_ns"] <= state["wrench_ns"] <= state["time_ns"]
    assert state["raw_wrench"][2] == -2
    assert state["wrench"][2] == -3  # existing contact was not silently zeroed
    assert state["wrench"][4] > 0
    np.testing.assert_array_equal(state["tau"], [3] * 7)
    np.testing.assert_array_equal(state["tau_ext"], [2] * 7)
    driver.command([0, 0, -0.0008, 0, 0, 0], hw.time.monotonic_ns())
    assert np.array(driver.callback().pos).reshape(4, 4)[2, 3] < 0
    driver.stop = True
    driver.callback().setFinished.assert_called_once()
    driver.close()
    assert robot.calls[-6:-2] == ["stopMove", "stopLoop", "stopReceive", "setMotionControlMode"]


@pytest.mark.parametrize("kind", ["overload", "nan", "missing", "frozen", "joint", "power", "id"])
def test_faults_prevent_rt_start(rig, kind):
    driver, robot = rig
    if kind == "overload":
        robot.force[2] = -12
    elif kind == "nan":
        robot.force[1] = np.nan
    elif kind == "missing":
        robot.error = -1
    elif kind == "frozen":
        robot.constant = True
    elif kind == "joint":
        robot.q[4] = 1.99
    elif kind == "power":
        robot.powerState = robot.rpc("powerState", "off")
    else:
        driver.config["robot_id_sha256"] = "f" * 64
    with pytest.raises((RuntimeError, ValueError)):
        driver.start()
    assert robot.rt_mode is None
    assert "setMotionControlMode" not in robot.calls


@pytest.mark.parametrize("kind", ["feedback", "command", "callback", "tracking"])
def test_watchdog_finishes_native_callback_and_latches(rig, kind):
    driver, robot = rig
    driver.start()
    if kind == "command":
        driver.last_command = -300_000_000
    elif kind == "feedback":
        driver.state["force_request_ns"] = -100_000_000
    elif kind == "callback":
        driver.last_tick = -25_000_000
    else:
        invalid = np.eye(4)
        invalid[1, 3] = 0.01
        driver.path = iter([invalid])
    driver.callback().setFinished.assert_called_once()
    with pytest.raises(RuntimeError):
        driver.command(np.zeros(6), hw.time.monotonic_ns())
    assert driver.fault
    driver.close()


def test_zero_hold_cancels_trajectory_without_force_drift(rig):
    driver, _ = rig
    driver.start()
    driver.command([0, 0, -0.0008, 0, 0, 0], hw.time.monotonic_ns())
    driver.command(np.zeros(6), hw.time.monotonic_ns())
    for pose in driver.path:
        np.testing.assert_array_equal(pose, np.eye(4))


def test_slow_rpc_is_not_retimestamped(rig, monkeypatch):
    driver, robot = rig
    driver.fc = robot
    samples = iter((1, 25_000_001))
    monkeypatch.setattr(hw.time, "monotonic_ns", lambda: next(samples))
    with pytest.raises(RuntimeError, match="Slow force RPC"):
        driver._sample()
    assert driver.wrench_rows[0][:2] == (1, 25_000_001)
    assert driver.force_row is None


def test_worker_protocol_preserves_every_wrench_row(rig, monkeypatch):
    from contextlib import nullcontext

    driver, robot = rig
    monkeypatch.setenv("ROKAE_ARMED", "YES")
    monkeypatch.setattr(hw, "_connection", lambda: nullcontext((driver.sdk, robot)))
    monkeypatch.setattr(hw.signal, "signal", lambda *_: None)
    messages = []
    requests = iter((driver.config, "read", "command", "read", "close"))

    def recv():
        request = next(requests)
        if isinstance(request, dict):
            return request
        if robot.rt_mode:
            robot.callback()
        return request, np.zeros(6), hw.time.monotonic_ns()

    def send(message):
        status, value, rows = message
        messages.append((status, value, rows.copy()))

    pipe = NS(closed=False, poll=lambda _: True, recv=recv, send=send)
    hw._serve(pipe)
    assert [m[0] for m in messages] == ["ready", "ok", "ok", "ok", "closed"]
    assert messages[-1][1] is None
    records = [row for _, _, rows in messages for row in rows]
    assert len(records) == robot.sample
    assert any(row[1] == messages[1][1]["wrench_ns"] for row in records)
    assert "stopMove" in robot.calls


def test_fault_sample_survives_shutdown(rig):
    driver, robot = rig
    driver.start()
    robot.force[2] = 16
    with pytest.raises(RuntimeError, match="limit exceeded"):
        driver._sample()
    assert driver.wrench_rows[-1][2][2] == 16
    assert driver.wrench_rows[-1][3][2] == 15
    driver.stop = True
    driver.callback()
    driver.close()

def test_endpoint_checked_before_mode_change(rig):
    driver, robot = rig
    driver.start_region = "extract"
    with pytest.raises(RuntimeError, match="initial endpoint"):
        driver.start()
    assert "setMotionControlMode" not in robot.calls


def test_driver_rechecks_latest_contact_and_socket(rig):
    driver, _ = rig
    driver.start()
    with pytest.raises(RuntimeError, match="workspace"):
        driver.command([0, 0, 0.0008, 0, 0, 0], hw.time.monotonic_ns())
    driver.state["wrench"][2] = 8.0
    with pytest.raises(RuntimeError, match="opposing"):
        driver.command([0, 0, -0.0008, 0, 0, 0], hw.time.monotonic_ns())
    driver.command(np.zeros(6), hw.time.monotonic_ns())
    driver.stop = True
    driver.callback()
    driver.close()

"""SpaceMouse 六轴相对遥操作。默认只读鼠标；--execute 才允许机械臂运动。

Python 环境：conda activate xcore。依赖本项目旁的 PySpaceMouse 可编辑安装。
控制：按住指定按钮，推/拉/旋转鼠标；松开按钮请求停止本次 ServoJ。
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import os
import signal
import threading
import time

import numpy as np


ARM_IPS = {"left": "ROKAE_HOST_UNSET", "right": "ROKAE_HOST_UNSET"}
AXES = ("x", "y", "z", "roll", "pitch", "yaw")
PERIOD = 0.02
INPUT_TIMEOUT = 0.25
MAX_LATENESS = 0.01
MAX_JOINT_SPEED = 0.25  # rad/s，每关节；不自动缩放不可接受的逆解
MAX_JOINT_ACCEL = 1.0  # rad/s²，每关节
MAX_TRACKING_ERROR = 0.08  # rad


def checked(method, *args):
    ec = {}
    result = method(*args, ec)
    if ec.get("ec") != 0:
        raise RuntimeError(f"{method.__name__}: {ec}")
    return result


def seven(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise ValueError("需要七个有限关节角，不支持附加轴")
    return values


def rotation_vector(vector):
    """Rodrigues：旋转向量（rad）转旋转矩阵，避免直接累加欧拉角。"""
    x, y, z = vector
    k = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = float(np.linalg.norm(vector))
    if angle < 1e-8:
        return np.eye(3) + k + 0.5 * k @ k
    return np.eye(3) + math.sin(angle) / angle * k + (1 - math.cos(angle)) / angle**2 * k @ k


def rotation_distance(a, b):
    return math.acos(float(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))


def integrate(pose, velocity, dt, frame):
    result = pose.copy()
    delta = rotation_vector(velocity[3:] * dt)
    if frame == "base":
        result[:3, 3] += velocity[:3] * dt
        result[:3, :3] = delta @ pose[:3, :3]
    elif frame == "tool":
        result[:3, 3] += pose[:3, :3] @ (velocity[:3] * dt)
        result[:3, :3] = pose[:3, :3] @ delta
    else:
        raise ValueError("frame 必须为 base 或 tool")
    return result


def filter_axes(axes, deadzone, mapping):
    values = np.asarray(axes, dtype=float)
    if values.shape != (6,) or not np.isfinite(values).all():
        raise ValueError("无效的六轴输入")
    values = np.clip(values, -1, 1)
    values = np.sign(values) * np.maximum(np.abs(values) - deadzone, 0) / (1 - deadzone)
    # 只接受正交旋转映射；平移和旋转使用相同的右手坐标变换。
    values = np.r_[mapping @ values[:3], mapping @ values[3:]]
    for start in (0, 3):
        values[start:start + 3] /= max(1., np.linalg.norm(values[start:start + 3]))
    return values


@dataclass(frozen=True)
class Sample:
    axes: tuple = (0.,) * 6
    buttons: tuple = ()
    motion_at: float = -math.inf
    packet_at: float = -math.inf


class MouseReader:
    """1 ms 轮询并复制状态；缓存 read() 不会刷新数据有效期。"""
    def __init__(self, device_path=None):
        import pyspacemouse as mouse
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = Sample()
        self.error = None
        self.reports = 0
        self.motion_reports = 0
        self.nonzero_reports = 0
        self.path = device_path or choose_device()
        self.device = mouse.open_by_path(
            self.path, axis_convention=mouse.AxisConvention.HID_Z_UP,
            callback=self._packet, dof_callback=self._motion,
        )
        self.button_names = tuple(self.device.info.button_names)
        self.thread = threading.Thread(target=self._run, name="spacemouse-reader", daemon=True)
        self.thread.start()

    def _packet(self, state):
        with self.lock:
            self.reports += 1
            self.latest = Sample(tuple(getattr(state, a) for a in AXES), tuple(state.buttons),
                                 self.latest.motion_at, time.monotonic())

    def _motion(self, state):
        with self.lock:
            self.motion_reports += 1
            self.nonzero_reports += any(abs(getattr(state, a)) > .08 for a in AXES)
            self.latest = Sample(tuple(getattr(state, a) for a in AXES), tuple(state.buttons),
                                 time.monotonic(), self.latest.packet_at)

    def _run(self):
        try:
            while not self.stop.is_set():
                self.device.read()
                self.stop.wait(.001)
        except Exception as exc:
            self.error = exc

    def snapshot(self):
        if self.error is not None:
            raise RuntimeError(f"SpaceMouse 读取失败：{self.error}") from self.error
        if not self.thread.is_alive():
            raise RuntimeError("SpaceMouse 读取线程已退出")
        with self.lock:
            return self.latest

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        if self.thread.is_alive():
            raise RuntimeError("SpaceMouse 线程未退出，未并发关闭 HID 句柄")
        self.device.close()


def choose_device():
    import pyspacemouse as mouse
    # Linux 的 hidraw 不会分离内核驱动；Universal Receiver 有多个 HID 接口。
    import hidraw
    supported = {(vid, pid) for _, vid, pid in mouse.get_supported_devices()}
    paths = {os.fsdecode(d["path"]) for d in hidraw.enumerate()
             if (d["vendor_id"], d["product_id"]) in supported
             and d.get("usage_page") == 1 and d.get("usage") == 8}
    if not paths:
        paths = set(mouse.get_connected_devices_by_path())
    if len(paths) != 1:
        raise RuntimeError(f"无法唯一选择六轴 HID 接口：{sorted(paths)}；使用 --device 指定")
    return next(iter(paths))


class Deadman:
    def __init__(self, button, deadzone):
        self.button, self.deadzone = button, deadzone
        self.ready = False
        self.active = False

    def update(self, sample, now):
        if not sample.buttons or sample.packet_at == -math.inf:
            return False
        if self.button >= len(sample.buttons):
            raise ValueError(f"设备只有 {len(sample.buttons)} 个按键")
        pressed = bool(sample.buttons[self.button])
        neutral = max(abs(v) for v in sample.axes) <= self.deadzone
        if self.active and not neutral and now - sample.motion_at > INPUT_TIMEOUT:
            raise RuntimeError("非零六轴输入已超时，停止运动")
        if now - sample.packet_at > INPUT_TIMEOUT:
            self.active = self.ready = False
            return False
        if not pressed:
            self.active = False
            self.ready = neutral
            return False
        if not self.active:
            if not self.ready or not neutral or now - sample.packet_at > INPUT_TIMEOUT:
                return False
            self.active, self.ready = True, False
        if not neutral and now - sample.motion_at > INPUT_TIMEOUT:
            raise RuntimeError("非零六轴输入已超时，停止运动")
        return True


def pose_matrix(sdk, pose):
    # SDK Frame.pos 与 trans/rpy 不自动同步；普通正逆解使用 trans/rpy。
    return np.asarray(sdk.utility.postureToTransArray(list(pose.trans) + list(pose.rpy))).reshape(4, 4)


def cartesian(sdk, matrix, reference):
    result = sdk.CartesianPosition(sdk.utility.transArrayToPosture(matrix.ravel().tolist()))
    result.pos = matrix.ravel().tolist()
    result.elbow = reference.elbow
    result.hasElbow = True
    result.confData = list(reference.confData)
    return result


def identity_toolset(sdk):
    tool = sdk.Toolset()
    for name in ("end", "ref"):
        frame = sdk.Frame([0.] * 6)
        frame.pos = np.eye(4).ravel().tolist()
        setattr(tool, name, frame)
    return tool


class RobotLink:
    """仅控制所选 AR 单臂；check 不调用模式、上电或运动接口。"""
    def __init__(self, sdk, args):
        self.sdk, self.args = sdk, args
        self.robot = sdk.ArRobot()
        self.connected = self.owns_control = self.servo = self.moving = False
        self.rt = None
        self.toolset = identity_toolset(sdk)
        self.tcp = np.asarray(sdk.utility.postureToTransArray(
            list(args.tcp_xyz) + list(np.radians(args.tcp_rpy_deg)))).reshape(4, 4)
        self.tcp_inverse = np.linalg.inv(self.tcp)

    def connect(self):
        self.robot.connectToRobot(self.args.robot_ip or ARM_IPS[self.args.arm], self.args.local_ip)
        self.connected = True
        if checked(self.robot.operationState) != self.sdk.OperationState.idle:
            raise RuntimeError("机械臂不处于 idle；先结束原控制会话")
        self.model = self.robot.model()
        self.q = seven(checked(self.robot.jointPos))
        if np.max(np.abs(seven(checked(self.robot.jointVel)))) > .01:
            raise RuntimeError("机械臂尚未静止")
        self.reference = checked(self.model.calcFk, self.q.tolist(), self.toolset)
        if not math.isfinite(self.reference.elbow):
            raise RuntimeError("起点臂角无效")
        self.flange = pose_matrix(self.sdk, self.reference)
        measured = pose_matrix(self.sdk, checked(self.robot.cartPosture, self.sdk.CoordinateType.flangeInBase))
        if (np.linalg.norm(self.flange[:3, 3] - measured[:3, 3]) > .001
                or rotation_distance(self.flange[:3, :3], measured[:3, :3]) > .01):
            raise RuntimeError("模型与实际法兰位姿不一致，需核对机型及基坐标系")
        limits = self.sdk.PyTypeVectorArrayDouble2()
        if not checked(self.robot.getSoftLimit, limits):
            raise RuntimeError("需要控制器启用关节软限位")
        self.limits = np.asarray(limits.content(), dtype=float)
        if (self.limits.shape != (7, 2) or not np.isfinite(self.limits).all()
                or np.any(self.limits[:, 0] >= self.limits[:, 1])):
            raise RuntimeError("关节软限位无效")
        self.home = self.flange @ self.tcp
        self.target = self.home.copy()
        start = time.monotonic()
        roundtrip = self.solve(self.target)
        duration = time.monotonic() - start
        if np.max(np.abs(roundtrip - self.q)) > .002:
            raise RuntimeError("起点 FK→IK 关节不一致，拒绝可能切换构型的目标")
        print(f"AR {self.args.arm}: q(rad)={self.q.round(5).tolist()}", flush=True)
        print(f"TCP(m)={self.home[:3, 3].round(5).tolist()}, 起点IK={duration*1000:.2f} ms", flush=True)
        if duration >= PERIOD - MAX_LATENESS:
            raise RuntimeError("逆解耗时超过 50 Hz 循环预算，需更换运动学后端")

    def solve(self, tcp_target):
        position = cartesian(self.sdk, tcp_target @ self.tcp_inverse, self.reference)
        q = seven(checked(self.model.calcIk, position, self.toolset))
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            raise RuntimeError("逆解超出关节软限位")
        return q

    def enable(self, should_stop):
        def guard():
            if should_stop():
                raise RuntimeError("收到退出请求，取消上使能")
        guard()
        if checked(self.robot.operationState) != self.sdk.OperationState.idle:
            raise RuntimeError("上使能前状态已改变")
        power = checked(self.robot.powerState)
        mode = checked(self.robot.operateMode)
        if power not in (self.sdk.PowerState.on, self.sdk.PowerState.off):
            raise RuntimeError(f"机械臂电源状态异常：{power}")
        if power == self.sdk.PowerState.on and mode != self.sdk.OperateMode.automatic:
            raise RuntimeError("手动上电中，请先在现场停止并下电")
        guard()
        self.owns_control = True
        checked(self.robot.setOperateMode, self.sdk.OperateMode.automatic)
        self.wait_state(self.robot.operateMode, self.sdk.OperateMode.automatic)
        guard()
        checked(self.robot.setMotionControlMode, self.sdk.MotionControlMode.RtCommandMode)
        self.rt = self.robot.getRtMotionController()
        guard()
        checked(self.robot.setPowerState, True)
        self.wait_state(self.robot.powerState, self.sdk.PowerState.on)
        guard()

    def wait_state(self, method, expected):
        until = time.monotonic() + 5
        while checked(method) != expected:
            if time.monotonic() > until:
                raise RuntimeError(f"等待 {method.__name__} 超时")
            time.sleep(.02)

    def begin(self, should_stop):
        self.q = seven(checked(self.robot.jointPos))
        if np.max(np.abs(seven(checked(self.robot.jointVel)))) > .01:
            raise RuntimeError("重新开始前尚未静止")
        self.reference = checked(self.model.calcFk, self.q.tolist(), self.toolset)
        self.target = pose_matrix(self.sdk, self.reference) @ self.tcp
        if np.max(np.abs(self.solve(self.target) - self.q)) > .002:
            raise RuntimeError("重新使能时逆解不连续")
        self.q_velocity = np.zeros(7)
        self.cart_velocity = np.zeros(6)
        if should_stop():
            return False
        self.servo = True  # 即使调用部分失败，finally 也尝试关闭。
        checked(self.rt.setServoJoint, PERIOD, PERIOD, 0.)
        if should_stop():
            self.halt()
            return False
        self.moving = True
        self.rt.startMove(self.sdk.RtControllerMode.jointPosition)
        if should_stop():
            self.halt()
            return False
        self.send(self.q)
        return True

    def send(self, q):
        command = self.sdk.JointPosition()
        command.joints = q.tolist()
        self.rt.sendCommand(command)

    def halt(self):
        if self.moving:
            self.rt.stopMove()
            self.moving = False
        if self.servo:
            self.rt.stopServoJoint()
            self.servo = False

    def step(self, axes, deadline, should_stop):
        if self.rt.hasMotionError():
            raise RuntimeError("实时运动错误")
        actual = seven(checked(self.robot.jointPos))
        if np.max(np.abs(actual - self.q)) > MAX_TRACKING_ERROR:
            raise RuntimeError("实际关节位置与发送目标偏差过大")
        desired = axes * np.array([self.args.linear_speed] * 3 + [math.radians(self.args.angular_speed)] * 3)
        # 对笛卡尔速度做加速度限制；拒绝过大的关节逆解而不破坏几何路径。
        acceleration = np.array([.05] * 3 + [math.radians(30)] * 3)
        velocity = self.cart_velocity + np.clip(desired - self.cart_velocity, -acceleration * PERIOD, acceleration * PERIOD)
        target = integrate(self.target, velocity, PERIOD, self.args.frame)
        if np.linalg.norm(target[:3, 3] - self.home[:3, 3]) > self.args.max_distance:
            raise RuntimeError("超过相对本次启动点的平移范围")
        if rotation_distance(self.home[:3, :3], target[:3, :3]) > math.radians(self.args.max_angle):
            raise RuntimeError("超过相对本次启动点的旋转范围")
        q = self.solve(target) if np.any(velocity) else self.q.copy()
        qv = (q - self.q) / PERIOD
        if np.max(np.abs(qv)) > MAX_JOINT_SPEED:
            raise RuntimeError("逆解关节速度过大或构型跳变")
        if np.max(np.abs(qv - self.q_velocity)) / PERIOD > MAX_JOINT_ACCEL:
            raise RuntimeError("逆解关节加速度过大")
        # SDK 查询/逆解返回后再次检查按钮、信号与时序，拒绝陈旧命令。
        if should_stop():
            self.halt()
            return False
        if time.monotonic() - deadline > MAX_LATENESS:
            raise RuntimeError("50 Hz 控制超期，停止且不补发追帧")
        self.send(q)
        self.q, self.q_velocity = q, qv
        self.target, self.cart_velocity = target, velocity
        return True

    def close(self):
        errors = []
        def attempt(action):
            try:
                action()
            except Exception as exc:
                errors.append(str(exc))
        if self.owns_control:
            if self.moving:
                attempt(self.rt.stopMove)
            if self.servo:
                attempt(self.rt.stopServoJoint)
            attempt(lambda: checked(self.robot.setPowerState, False))
            before = len(errors)
            attempt(lambda: self.wait_state(self.robot.powerState, self.sdk.PowerState.off))
            if len(errors) == before:
                attempt(lambda: checked(self.robot.setMotionControlMode, self.sdk.MotionControlMode.Idle))
            else:
                print("无法确认下电，请现场检查机械臂状态。", flush=True)
        if self.connected:
            attempt(lambda: checked(self.robot.disconnectFromRobot))
        if errors:
            raise RuntimeError("退出清理失败：" + "; ".join(errors))


def monitor(reader, args, stop):
    until = time.monotonic() + args.seconds if args.seconds else math.inf
    print(f"HID={reader.path}; 按键索引={dict(enumerate(reader.button_names))}", flush=True)
    while not stop.is_set() and time.monotonic() < until:
        s = reader.snapshot()
        age = time.monotonic() - s.motion_at
        print(f"xyz/rpy={np.round(s.axes, 3).tolist()} buttons={list(s.buttons)} motion_age={age:.3f}s", flush=True)
        stop.wait(.1)
    print(f"实际报告={reader.reports}, 六轴报告={reader.motion_reports}, 非零报告={reader.nonzero_reports}", flush=True)


def teleoperate(link, reader, args, stop):
    if args.button >= len(reader.button_names):
        raise ValueError("--button 超出设备按键范围")
    mapping = rotation_vector(np.array([0., 0., math.radians(args.mouse_yaw_deg)]))
    gate = Deadman(args.button, args.deadzone)
    # 必须确实收到设备数据，不能把无线接收器可打开当成鼠标在线。
    if reader.motion_reports == 0:
        raise RuntimeError("尚未收到鼠标数据；先运行 monitor 并移动鼠标/测试按键")
    link.enable(stop.is_set)
    print(f"先回中并松开按键，再按住按钮 {args.button} ({reader.button_names[args.button]}) 操作；Ctrl+C 下电退出", flush=True)
    until = time.monotonic() + args.seconds if args.seconds else math.inf
    deadline = time.monotonic()
    while not stop.is_set() and time.monotonic() < until:
        stop.wait(max(0., deadline - time.monotonic()))
        if stop.is_set():
            break
        sample = reader.snapshot()
        active = gate.update(sample, time.monotonic())
        if not active:
            link.halt()
            deadline = time.monotonic() + PERIOD
            continue
        def should_stop():
            return stop.is_set() or not gate.update(reader.snapshot(), time.monotonic())
        if not link.moving:
            link.begin(should_stop)
            deadline = time.monotonic() + PERIOD
            continue
        axes = filter_axes(sample.axes, args.deadzone, mapping)
        link.step(axes, deadline, should_stop)
        deadline += PERIOD


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("list", "monitor", "check", "teleop"), default="monitor")
    p.add_argument("--device", help="HID 路径，例如 /dev/hidraw0；默认自动选择六轴接口")
    p.add_argument("--seconds", type=float, default=0., help="运行秒数，0 表示持续运行")
    p.add_argument("--arm", choices=tuple(ARM_IPS))
    p.add_argument("--robot-ip")
    p.add_argument("--local-ip", default="ROKAE_HOST_UNSET")
    p.add_argument("--execute", action="store_true", help="实际启动所选臂的遥操作")
    p.add_argument("--frame", choices=("base", "tool"), default="base")
    p.add_argument("--button", type=int, default=0, help="按住使能的按键索引；先用 monitor 确认")
    p.add_argument("--deadzone", type=float, default=.08)
    p.add_argument("--linear-speed", type=float, default=.02, help="平移合速度上限 m/s")
    p.add_argument("--angular-speed", type=float, default=10., help="旋转合速度上限 deg/s")
    p.add_argument("--mouse-yaw-deg", type=float, default=0., help="鼠标轴到控制轴的 Z 轴旋转 deg")
    p.add_argument("--tcp-xyz", nargs=3, type=float, default=[0., 0., 0.], help="TCP 相对法兰 xyz，m")
    p.add_argument("--tcp-rpy-deg", nargs=3, type=float, default=[0., 0., 0.], help="TCP 相对法兰 Rx Ry Rz，deg")
    p.add_argument("--max-distance", type=float, default=.1, help="相对启动 TCP 的最大距离 m")
    p.add_argument("--max-angle", type=float, default=45., help="相对启动姿态的最大角度 deg")
    a = p.parse_args(argv)
    numeric = [a.seconds, a.deadzone, a.linear_speed, a.angular_speed, a.mouse_yaw_deg,
               a.max_distance, a.max_angle, *a.tcp_xyz, *a.tcp_rpy_deg]
    if not all(math.isfinite(v) for v in numeric):
        p.error("参数必须为有限数值")
    if not 0 <= a.deadzone < 1 or a.seconds < 0 or a.button < 0:
        p.error("死区范围 [0,1)，秒数和按键索引不得为负")
    if min(a.linear_speed, a.angular_speed, a.max_distance, a.max_angle) <= 0:
        p.error("速度和运动范围必须为正")
    if a.mode in ("check", "teleop") and a.arm is None:
        p.error("机械臂模式必须显式指定 --arm left/right")
    if a.mode == "teleop" and not a.execute:
        p.error("实际联动需要 --execute；只检查模型请用 --mode check")
    return a


def main(argv=None):
    args = parse_args(argv)
    stop = threading.Event()
    def request_stop(signum, frame):
        stop.set()
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    if args.mode == "list":
        import pyspacemouse
        print("源码：", pyspacemouse.__file__)
        print("设备：", pyspacemouse.get_connected_devices_by_path())
        print("自动选择：", choose_device())
        return
    reader = link = None
    try:
        if args.mode in ("monitor", "teleop"):
            reader = MouseReader(args.device)
        if args.mode == "monitor":
            monitor(reader, args, stop)
            return
        import xCoreSDK_python as sdk
        link = RobotLink(sdk, args)
        if stop.is_set():
            return
        link.connect()
        if stop.is_set():
            return
        if args.mode == "check":
            print("模型、坐标系、软限位及起点逆解检查通过；未上使能、未发送运动。")
            return
        teleoperate(link, reader, args, stop)
    finally:
        try:
            if link is not None:
                link.close()
        finally:
            if reader is not None:
                reader.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"停止：{exc}") from exc

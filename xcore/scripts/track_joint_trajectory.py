import argparse
import csv
import faulthandler
import ipaddress
import logging
import math
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path


LOGGER = logging.getLogger(__name__)
ARM_IPS = {"left": "ROKAE_HOST_UNSET", "right": "ROKAE_HOST_UNSET"}
ARM_NAMES = {"left": "左臂", "right": "右臂"}
HEADER = tuple(f"q{i}" for i in range(1, 8))
PERIOD = 0.01
STATE_TIMEOUT = 5.0
STABLE_TIME = 0.2
POLL_INTERVAL = 0.02
VELOCITY_TOLERANCE = 0.01
DIAGNOSTIC_INTERVAL = 10.0
# 速度来源：SDK FollowPosition_7.setScale，仅用作软件参考，非 ServoJ 硬件限值。
SDK_FOLLOW_MAX_VELOCITY = tuple(math.radians(value) for value in (120, 120, 180, 180, 200, 200, 200))
# 用户指定的软件加速度校验上限，不修改控制器内部限制。
MAX_ACCELERATION = 15.0


class StopRequested(Exception):
    pass


@dataclass(frozen=True)
class Trajectory:
    points: tuple
    peak_velocity: float
    peak_acceleration: float

    @property
    def duration(self):
        return (len(self.points) - 1) * PERIOD


@dataclass
class TimingStats:
    count: int = 0
    first_send: float = 0.0
    last_send: float = 0.0
    min_interval: float = math.inf
    max_interval: float = 0.0
    max_lateness: float = 0.0

    def record(self, sent_at, deadline):
        if self.count:
            interval = sent_at - self.last_send
            self.min_interval = min(self.min_interval, interval)
            self.max_interval = max(self.max_interval, interval)
        else:
            self.first_send = sent_at
        self.count += 1
        self.last_send = sent_at
        self.max_lateness = max(self.max_lateness, sent_at - deadline)

    def report(self):
        if self.count < 2:
            LOGGER.info("已下发 %d 条 ServoJ 命令。", self.count)
            return
        mean = (self.last_send - self.first_send) / (self.count - 1)
        LOGGER.info(
            "ServoJ 下发 %d 条（含末点保持和结束帧）；间隔 min/mean/max="
            "%.3f/%.3f/%.3f ms，最大迟到 %.3f ms。",
            self.count, self.min_interval * 1000, mean * 1000,
            self.max_interval * 1000, self.max_lateness * 1000,
        )


@dataclass
class Session:
    robot: object
    sdk: object
    stop_event: object
    trace_calls: bool = True
    connect_requested: bool = False
    control_requested: bool = False
    nrt_motion_requested: bool = False
    rt_mode_requested: bool = False
    servo_requested: bool = False
    rt_motion_requested: bool = False
    rt: object = None

    def check(self):
        if self.stop_event.is_set():
            raise StopRequested("收到退出请求")

    def call(self, method, *args, trace=None):
        self.check()
        trace = self.trace_calls if trace is None else trace
        if trace:
            label = f"{method}({', '.join(repr(arg) for arg in args)})"
            result = logged_call(label, lambda: checked_call(self.robot, method, *args))
        else:
            result = checked_call(self.robot, method, *args)
        self.check()
        return result


def logged_call(label, action):
    started = time.monotonic()
    LOGGER.info("SDK 开始：%s", label)
    try:
        result = action()
    except BaseException:
        LOGGER.warning("SDK 未完成：%s（%.3f s）", label, time.monotonic() - started)
        raise
    LOGGER.info("SDK 完成：%s（%.3f s）", label, time.monotonic() - started)
    return result


def diagnostic_call(label, action, interval=DIAGNOSTIC_INTERVAL):
    """独立的原生诊断定时器仅打印堆栈，不中断 SDK、不终止进程。阶段不可嵌套。"""
    LOGGER.info("阶段开始：%s；持续 %.1f s 未返回将打印线程堆栈。", label, interval)
    started = time.monotonic()
    armed = False
    try:
        try:
            faulthandler.dump_traceback_later(interval, repeat=True, file=sys.stderr, exit=False)
            armed = True
        except Exception as exc:
            LOGGER.warning("无法启用阻塞堆栈诊断：%s", exc)
        result = action()
        LOGGER.info("阶段完成：%s（%.3f s）", label, time.monotonic() - started)
        return result
    except BaseException:
        LOGGER.warning("阶段未完成：%s（%.3f s）", label, time.monotonic() - started)
        raise
    finally:
        if armed:
            try:
                faulthandler.cancel_dump_traceback_later()
            except Exception as exc:
                LOGGER.warning("取消阻塞堆栈诊断失败：%s", exc)


def load_sdk():
    import xCoreSDK_python

    return xCoreSDK_python


def finite_positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("必须是有限的正数")
    return number


def finite_nonnegative(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("必须是有限的非负数")
    return number


def ipv4_address(value):
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as exc:
        raise argparse.ArgumentTypeError(f"无效 IPv4 地址：{value}") from exc
    if address.is_unspecified or address.is_multicast or address.is_loopback:
        raise argparse.ArgumentTypeError("请使用与机器人通信的本机网卡 IPv4 地址")
    return str(address)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="AR 七轴 CSV 轨迹：ServoJ 100 Hz；默认仅离线校验，--execute 才操作实机。"
    )
    parser.add_argument("--arm", choices=ARM_IPS, required=True, help="left=.160；right=.161")
    parser.add_argument("--trajectory", type=Path, required=True, help="带 q1,...,q7 表头的 CSV")
    parser.add_argument(
        "--local-ip", type=ipv4_address,
        help="可选的本机 IPv4 地址；未指定时不传给 SDK，由 SDK 自动选择",
    )
    parser.add_argument("--units", choices=("rad", "deg"), default="rad", help="CSV 角度单位")
    parser.add_argument("--execute", action="store_true", help="连接并操作实机，否则仅离线检查")
    parser.add_argument(
        "--max-velocity", type=finite_positive,
        help="可选的各轴共同速度上限，rad/s；与 SDK 逐轴参考上限取较小值",
    )
    parser.add_argument(
        "--max-acceleration", type=finite_positive, default=MAX_ACCELERATION,
        help="各轴加速度检查上限，rad/s²；默认及最高 15，可进一步收紧",
    )
    parser.add_argument("--position-tolerance-deg", type=finite_positive, default=0.1, help="起点/末点逐轴到位容差，度（默认 0.1）")
    parser.add_argument("--tracking-error-deg", type=finite_positive, default=5.0, help="反馈与上一条命令的逐轴误差上限，度（默认 5）")
    parser.add_argument("--home-timeout", type=finite_positive, default=120.0, help="回起点超时，秒")
    parser.add_argument("--settle-timeout", type=finite_positive, default=5.0, help="最后一帧发出后等待末点稳定的超时，秒")
    parser.add_argument(
        "--max-lateness-ms", type=finite_positive, default=5.0,
        help="反馈查询合计耗时预算及发送允许迟到量，ms，必须小于 10（默认 5）",
    )
    parser.add_argument("--lookahead", type=finite_positive, default=PERIOD, help="ServoJ 前瞻时间，秒（默认 0.01）")
    parser.add_argument("--gain", type=finite_nonnegative, default=0.0, help="ServoJ 增益（按 SDK 示例默认 0）")
    args = parser.parse_args(argv)
    if args.max_lateness_ms >= PERIOD * 2000:
        parser.error("--max-lateness-ms 必须小于一个完整周期（10 ms），不允许追帧补发。")
    if args.position_tolerance_deg >= args.tracking_error_deg:
        parser.error("到位容差必须小于跟踪误差上限。")
    if args.settle_timeout <= STABLE_TIME:
        parser.error(f"--settle-timeout 必须大于稳定确认时间 {STABLE_TIME} 秒。")
    if args.local_ip in ARM_IPS.values():
        parser.error("--local-ip 是本机地址，不能使用机械臂地址。")
    args.max_velocity = tuple(
        min(limit, args.max_velocity) if args.max_velocity is not None else limit
        for limit in SDK_FOLLOW_MAX_VELOCITY
    )
    args.max_acceleration = min(args.max_acceleration, MAX_ACCELERATION)
    return args


def joint_limits(values, label):
    limits = (values,) * 7 if isinstance(values, (int, float)) else tuple(values)
    if len(limits) != 7 or not all(math.isfinite(value) and value > 0 for value in limits):
        raise ValueError(f"{label}必须是一个有限正数或七个逐轴有限正数。")
    return limits


def load_trajectory(path, units, max_velocity, max_acceleration):
    velocity_limits = joint_limits(max_velocity, "速度上限")
    acceleration_limits = joint_limits(max_acceleration, "加速度上限")
    points = []
    factor = math.pi / 180 if units == "deg" else 1.0
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next(reader, None)
        if header is None or tuple(cell.strip() for cell in header) != HEADER:
            raise ValueError("CSV 第一行必须严格按顺序为 q1,q2,q3,q4,q5,q6,q7。")
        for row in reader:
            if len(row) != 7:
                raise ValueError(f"CSV 第 {reader.line_num} 行必须有 7 列，实际为 {len(row)} 列。")
            try:
                point = tuple(float(cell) * factor for cell in row)
            except ValueError as exc:
                raise ValueError(f"CSV 第 {reader.line_num} 行含非数值或空字段。") from exc
            if not all(math.isfinite(value) for value in point):
                raise ValueError(f"CSV 第 {reader.line_num} 行包含 NaN、Inf 或溢出值。")
            points.append(point)
    if len(points) < 2:
        raise ValueError("轨迹至少需要两帧（不含表头）。")

    peak_velocity = 0.0
    peak_acceleration = 0.0
    previous_velocity = (0.0,) * 7
    # 从静止开始，末点也需静止；把首末速度与零速度之间的过渡纳入检查。
    for index in range(1, len(points) + 1):
        velocity = (
            tuple((b - a) / PERIOD for a, b in zip(points[index - 1], points[index]))
            if index < len(points) else (0.0,) * 7
        )
        for axis, (current, previous) in enumerate(zip(velocity, previous_velocity), 1):
            acceleration = abs(current - previous) / PERIOD
            peak_velocity = max(peak_velocity, abs(current))
            peak_acceleration = max(peak_acceleration, acceleration)
            velocity_limit = velocity_limits[axis - 1]
            acceleration_limit = acceleration_limits[axis - 1]
            if not math.isfinite(current) or abs(current) > velocity_limit:
                raise ValueError(f"帧 {index}，q{axis} 速度 {current:.6g} rad/s 超过 {velocity_limit:g}。")
            if not math.isfinite(acceleration) or acceleration > acceleration_limit:
                raise ValueError(f"帧 {index}，q{axis} 加速度 {acceleration:.6g} rad/s² 超过 {acceleration_limit:g}（含静止衔接）。")
        previous_velocity = velocity
    return Trajectory(tuple(points), peak_velocity, peak_acceleration)


def checked_call(obj, method, *args):
    ec = {}
    result = getattr(obj, method)(*args, ec)
    if ec.get("ec") != 0:
        raise RuntimeError(f"{method} 失败：{ec}")
    return result


def wait_for_state(robot, method, expected, session=None):
    LOGGER.info("等待 %s 达到 %s。", method, expected)
    deadline = time.monotonic() + STATE_TIMEOUT
    while True:
        if session is not None:
            session.check()
        actual = checked_call(robot, method)
        if actual == expected:
            LOGGER.info("已确认 %s = %s。", method, expected)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"等待 {method} 超时：预期 {expected}，实际 {actual}")
        if session is None:
            time.sleep(POLL_INTERVAL)
        else:
            session.stop_event.wait(POLL_INTERVAL)


def seven_values(values, label, exact=False):
    values = tuple(values)
    if len(values) < 7 or (exact and len(values) != 7):
        raise RuntimeError(f"{label} 需要 7 个关节数值，实际为 {len(values)} 个。")
    result = values[:7]
    if not all(math.isfinite(value) for value in result):
        raise RuntimeError(f"{label} 含非有限数值。")
    return result


def at_target(position, velocity, target, tolerance):
    return (
        max(abs(actual - desired) for actual, desired in zip(position, target)) <= tolerance
        and max(abs(value) for value in velocity) <= VELOCITY_TOLERANCE
    )


def read_nrt_state(session, trace=False):
    position = seven_values(session.call("jointPos", trace=trace), "当前关节位置")
    velocity = seven_values(session.call("jointVel", trace=trace), "当前关节速度")
    return position, velocity


def check_soft_limits(session, trajectory, current):
    output = session.sdk.PyTypeVectorArrayDouble2()
    enabled = session.call("getSoftLimit", output)
    if not enabled:
        raise RuntimeError("控制器软限位未启用；拒绝运动，请先由现场确认安全配置。")
    limits = output.content()
    if len(limits) != 7:
        raise RuntimeError("未取得完整的七轴软限位。")
    for axis, bounds in enumerate(limits, 1):
        if len(bounds) != 2 or not all(math.isfinite(value) for value in bounds) or bounds[0] >= bounds[1]:
            raise RuntimeError(f"q{axis} 软限位无效：{bounds}")
        lower, upper = bounds
        if not lower <= current[axis - 1] <= upper:
            raise RuntimeError(f"当前 q{axis} 已超出软限位 [{lower:g}, {upper:g}] rad。")
        for index, point in enumerate(trajectory.points):
            if not lower <= point[axis - 1] <= upper:
                raise RuntimeError(f"帧 {index}，q{axis}={point[axis - 1]:g} 超出软限位 [{lower:g}, {upper:g}] rad。")


def prepare(session, trajectory):
    sdk = session.sdk
    info = session.call("robotInfo")
    LOGGER.info("机型：%s；轴数：%s；控制器版本：%s。", info.type, info.joint_num, info.version)
    if info.joint_num != 7:
        raise RuntimeError("所连接机器人不是七轴，拒绝执行。")
    state = session.call("operationState")
    if state != sdk.OperationState.idle:
        raise RuntimeError(f"目标臂不是空闲状态（{state}）；请先结束拖拽或其他控制程序。")
    if session.call("powerState") not in (sdk.PowerState.on, sdk.PowerState.off):
        raise RuntimeError("目标臂存在急停、安全门或未知电源状态，拒绝自动恢复。")
    position, velocity = read_nrt_state(session, trace=True)
    if max(abs(value) for value in velocity) > VELOCITY_TOLERANCE:
        raise RuntimeError("目标臂尚未静止，拒绝接管。")
    check_soft_limits(session, trajectory, position)

    # 在首个改变状态的调用之前登记，SDK 报错也可能已经改变控制器状态。
    session.check()
    session.control_requested = True
    session.call("setPowerState", False)
    wait_for_state(session.robot, "powerState", sdk.PowerState.off, session)
    session.call("setMotionControlMode", sdk.MotionControlMode.NrtCommandMode)
    session.call("setOperateMode", sdk.OperateMode.automatic)
    wait_for_state(session.robot, "operateMode", sdk.OperateMode.automatic, session)
    session.call("moveReset")
    session.call("setPowerState", True)
    wait_for_state(session.robot, "powerState", sdk.PowerState.on, session)


def move_to_start(session, target, args):
    tolerance = math.radians(args.position_tolerance_deg)
    position, velocity = read_nrt_state(session, trace=True)
    if not at_target(position, velocity, target, tolerance):
        command = session.sdk.MoveAbsJCommand(list(target), 100.0, 0.0)
        command.jointSpeed = 0.3
        command_id = session.sdk.PyString()
        session.nrt_motion_requested = True
        session.call("moveAppend", [command], command_id, trace=True)
        LOGGER.info("以 30%% 关节速度移动到轨迹第一帧（无转弯区）。")
        session.call("moveStart", trace=True)
    else:
        LOGGER.info("当前已在起点容差内，不下发回起点运动。")

    deadline = time.monotonic() + args.home_timeout
    stable_since = None
    while True:
        session.check()
        if session.call("powerState") != session.sdk.PowerState.on:
            raise RuntimeError("回起点阶段已离开上电状态。")
        state = session.call("operationState")
        if state not in (session.sdk.OperationState.idle, session.sdk.OperationState.moving):
            raise RuntimeError(f"回起点阶段运行状态异常：{state}")
        position, velocity = read_nrt_state(session)
        now = time.monotonic()
        if state == session.sdk.OperationState.idle and at_target(position, velocity, target, tolerance):
            if stable_since is None:
                stable_since = now
            if now - stable_since >= STABLE_TIME:
                LOGGER.info("起点已到位并确认静止。")
                return
        else:
            stable_since = None
        if now >= deadline:
            raise RuntimeError("等待起点到位/静止超时；不进入轨迹跟踪。")
        session.stop_event.wait(POLL_INTERVAL)


class FeedbackReader:
    """沿用拖拽脚本的普通查询，不依赖独立的实时状态订阅。"""

    def __init__(self, session, query_budget):
        self.session = session
        self.query_budget = query_budget
        self.serial = 0
        self.max_duration = 0.0

    def read(self):
        self.session.check()
        started = time.monotonic()
        position, velocity = read_nrt_state(self.session)
        duration = time.monotonic() - started
        self.max_duration = max(self.max_duration, duration)
        if duration > self.query_budget:
            raise RuntimeError(
                f"普通反馈查询 jointPos/jointVel 合计耗时 {duration * 1000:.3f} ms，"
                f"超过 {self.query_budget * 1000:.3f} ms 时序预算；不发送新目标。"
            )
        self.serial += 1
        return position, velocity


class PeriodicSender:
    def __init__(self, session, args, stats):
        self.session = session
        self.max_lateness = args.max_lateness_ms / 1000
        self.stats = stats
        self.command = session.sdk.JointPosition()
        self.deadline = time.monotonic()

    def wait(self):
        self.session.check()
        remaining = self.deadline - time.monotonic()
        if remaining > 0:
            self.session.stop_event.wait(remaining)
        self.session.check()

    def send(self, target, finished=False):
        self.session.check()
        self.command.joints = list(target)
        if finished:
            self.command.setFinished()
        self.session.check()
        sent_at = time.monotonic()
        lateness = sent_at - self.deadline
        if lateness > self.max_lateness:
            raise RuntimeError(f"100 Hz 下发超期 {lateness * 1000:.3f} ms，停止而不补发追帧。")
        self.session.rt.sendCommand(self.command)
        self.stats.record(sent_at, self.deadline)
        self.deadline += PERIOD
        self.session.check()


def check_tracking(session, feedback, target, error_limit):
    session.check()
    if session.rt.hasMotionError():
        raise RuntimeError("实时控制器报告运动错误。")
    position, velocity = feedback.read()
    if position is None:
        raise RuntimeError("缺少有效的关节反馈。")
    error = max(abs(actual - desired) for actual, desired in zip(position, target))
    if error > error_limit:
        raise RuntimeError(f"关节跟踪误差 {math.degrees(error):.3f}° 超过允许值。")
    return position, velocity


def stream_trajectory(session, trajectory, args, stats):
    sdk = session.sdk
    session.rt_mode_requested = True
    session.call("setMotionControlMode", sdk.MotionControlMode.RtCommandMode, trace=True)
    session.check()
    session.rt = logged_call("getRtMotionController()", session.robot.getRtMotionController)
    session.check()
    feedback = FeedbackReader(session, args.max_lateness_ms / 1000)
    position, velocity = logged_call("首次普通查询 jointPos()/jointVel()", feedback.read)
    tolerance = math.radians(args.position_tolerance_deg)
    if not at_target(position, velocity, trajectory.points[0], tolerance):
        raise RuntimeError("进入实时模式后起点位置/静止条件不满足，拒绝启动 ServoJ。")
    if session.call("powerState", trace=True) != sdk.PowerState.on:
        raise RuntimeError("进入实时模式后未处于上电状态。")

    LOGGER.info("准备以 100 Hz 下发 %d 帧七轴轨迹。", len(trajectory.points))
    session.check()
    session.servo_requested = True
    logged_call(
        f"setServoJoint({PERIOD}, {args.lookahead}, {args.gain})",
        lambda: checked_call(session.rt, "setServoJoint", PERIOD, args.lookahead, args.gain),
    )
    session.check()
    LOGGER.info("即将 startMove(jointPosition)；随后进入 100 Hz 区间，不逐帧打印。")
    session.check()
    session.rt_motion_requested = True
    session.rt.startMove(sdk.RtControllerMode.jointPosition)
    session.check()
    sender = PeriodicSender(session, args, stats)
    previous_target = trajectory.points[0]
    error_limit = math.radians(args.tracking_error_deg)
    last_index = len(trajectory.points) - 1
    index = 0
    settle_deadline = None
    stable_since = None
    last_serial = -1
    while True:
        sender.wait()
        position, velocity = check_tracking(session, feedback, previous_target, error_limit)
        target = trajectory.points[min(index, last_index)]
        sender.send(target)
        previous_target = target
        now = time.monotonic()
        if index >= last_index:
            if settle_deadline is None:
                settle_deadline = now + args.settle_timeout
            # 只有完整成功的新查询可以推进稳定确认，不能复用旧缓存宣称末点稳定。
            if feedback.serial != last_serial:
                if at_target(position, velocity, target, tolerance):
                    if stable_since is None:
                        stable_since = now
                    if now - stable_since >= STABLE_TIME:
                        break
                else:
                    stable_since = None
                last_serial = feedback.serial
            if now >= settle_deadline:
                raise RuntimeError("末点到位/静止确认超时。")
        index = min(index + 1, len(trajectory.points))

    # 结束帧也占据独立的 10 ms 时隙，不紧接末点命令突发发送。
    sender.wait()
    position, velocity = check_tracking(session, feedback, previous_target, error_limit)
    if not at_target(position, velocity, previous_target, tolerance):
        raise RuntimeError("发送结束帧前末点已离开到位/静止范围。")
    sender.send(previous_target, finished=True)
    if session.call("powerState", trace=True) != sdk.PowerState.on:
        raise RuntimeError("轨迹结束时电源状态异常。")
    LOGGER.info(
        "普通反馈查询 %d 次，最大合计耗时 %.3f ms（预算 %.3f ms）；不是控制器采样时间戳。",
        feedback.serial, feedback.max_duration * 1000, feedback.query_budget * 1000,
    )
    LOGGER.info("末点已到位并确认静止，开始停止控制并下电。")


def cleanup(session):
    success = True

    def attempt(label, action):
        nonlocal success
        try:
            logged_call(label, action)
            return True
        except Exception as exc:
            success = False
            LOGGER.error("%s失败：%s", label, exc)
            return False

    if session.control_requested:
        if session.rt is not None and session.rt_motion_requested:
            attempt("停止实时运动", lambda: session.rt.stopMove())
        if session.rt is not None and session.servo_requested:
            attempt("关闭 ServoJ", lambda: session.rt.stopServoJoint())
        if session.nrt_motion_requested and not session.rt_mode_requested:
            attempt("停止回起点运动", lambda: checked_call(session.robot, "stop"))
        # 停止运动或 ServoJ 失败不能阻断下电；清理不检查停止信号或断连标志。
        attempt("发送下电指令", lambda: checked_call(session.robot, "setPowerState", False))
        powered_off = attempt(
            "核验下电", lambda: wait_for_state(session.robot, "powerState", session.sdk.PowerState.off)
        )
        if powered_off:
            LOGGER.info("已确认所选机械臂下电。")
        else:
            LOGGER.critical("无法确认下电！请立即现场检查，必要时使用硬件急停。")
    else:
        powered_off = False

    if powered_off:
        if session.nrt_motion_requested and not session.rt_mode_requested:
            attempt("清空回起点指令", lambda: checked_call(session.robot, "moveReset"))
        attempt("退出运动控制模式", lambda: checked_call(session.robot, "setMotionControlMode", session.sdk.MotionControlMode.Idle))
        attempt("切换手动模式", lambda: checked_call(session.robot, "setOperateMode", session.sdk.OperateMode.manual))
    if session.connect_requested:
        attempt("断开连接", lambda: checked_call(session.robot, "disconnectFromRobot"))
    return success


def run(sdk, args, trajectory, stop_event):
    session = None
    stats = TimingStats()
    exit_code = 0
    try:
        if stop_event.is_set():
            raise StopRequested("收到退出请求")
        robot = diagnostic_call("创建 ArRobot 对象", sdk.ArRobot)
        session = Session(robot, sdk, stop_event)
        session.check()
        # 不注册 Python 连接回调，避免连接/断连期间依赖 SDK 回调线程重新获取 GIL。
        session.connect_requested = True
        connect_args = (ARM_IPS[args.arm],)
        if args.local_ip is not None:
            connect_args += (args.local_ip,)
        diagnostic_call(
            f"连接 {ARM_IPS[args.arm]}（本机 {args.local_ip or 'SDK 自动选择'}）",
            lambda: session.robot.connectToRobot(*connect_args),
        )
        session.check()
        diagnostic_call("状态与软限位检查、模式设置及上电", lambda: prepare(session, trajectory))
        session.trace_calls = False
        diagnostic_call("30% 回起点及静止确认", lambda: move_to_start(session, trajectory.points[0], args))
        diagnostic_call(
            "ServoJ 初始化、100 Hz 下发及末点确认",
            lambda: stream_trajectory(session, trajectory, args, stats),
            interval=trajectory.duration + args.settle_timeout + DIAGNOSTIC_INTERVAL,
        )
    except (StopRequested, KeyboardInterrupt):
        exit_code = 130
        LOGGER.warning("轨迹执行收到退出请求。")
    except Exception as exc:
        exit_code = 1
        LOGGER.error("轨迹执行失败：%s", exc)
    finally:
        if session is not None:
            LOGGER.info("正在清理所选机械臂，请等待完成，不要强制终止进程。")
            if not diagnostic_call("停止控制、下电核验与断连", lambda: cleanup(session)):
                exit_code = 1
        stats.report()
    if exit_code == 0:
        LOGGER.info("轨迹执行、下电和连接清理完成。")
    return exit_code


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    prefix = Path(sys.prefix).resolve()
    if prefix.name != "xcore" or not (prefix / "conda-meta").is_dir():
        LOGGER.error("请在 xcore Conda 环境中执行此脚本。")
        return 1
    LOGGER.info(
        "软件校验上限（非 ServoJ 硬件限值）：J1~J7 速度 %s rad/s（SDK FollowPosition_7 参考）；"
        "各轴加速度 %.6g rad/s²（用户配置，最高 15 rad/s²）。",
        tuple(round(value, 6) for value in args.max_velocity), args.max_acceleration,
    )
    try:
        trajectory = load_trajectory(args.trajectory, args.units, args.max_velocity, args.max_acceleration)
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        LOGGER.error("轨迹离线检查失败：%s", exc)
        return 1
    LOGGER.info(
        "目标：%s %s；本机：%s；反馈：jointPos/jointVel 普通查询，不启动实时状态订阅。",
        ARM_NAMES[args.arm], ARM_IPS[args.arm], args.local_ip or "SDK 自动选择",
    )
    LOGGER.info(
        "离线检查通过：%d 帧，时长 %.3f s，速度峰值 %.6g rad/s，加速度峰值 %.6g rad/s²。",
        len(trajectory.points), trajectory.duration, trajectory.peak_velocity, trajectory.peak_acceleration,
    )
    LOGGER.info("起点（rad）：%s；末点（rad）：%s。", trajectory.points[0], trajectory.points[-1])
    if not args.execute:
        LOGGER.info("仅离线校验：未加载 SDK、未连接机器人、未上电；未检查现场碰撞和控制器软限位。")
        return 0
    LOGGER.warning(
        "--execute 将操作实机：请确保轨迹及回起点路径无碰撞，负载、安装方向和安全配置正确，"
        "其他控制程序已退出，现场急停可用。软件不是安全控制器，100 Hz 不是硬实时保证。"
    )
    stop_event = threading.Event()
    stop_signal = None

    def request_stop(signum, frame):
        nonlocal stop_signal
        stop_signal = signum
        stop_event.set()

    previous_handlers = {}
    try:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, request_stop)
        try:
            sdk = diagnostic_call("导入 xCoreSDK_python", load_sdk)
        except (ImportError, OSError) as exc:
            LOGGER.error("无法加载 SDK：%s；请先按项目说明运行 scripts/setup_sdk.py。", exc)
            return 1
        exit_code = run(sdk, args, trajectory, stop_event)
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    if stop_signal is not None and exit_code in (0, 130):
        return 128 + stop_signal
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())


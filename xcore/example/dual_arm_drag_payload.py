"""AR 双臂带负载配置的拖动示教：先设置夹爪负载，再 enableDrag。
顶部参数全部填好后运行会连接实机；Ctrl+C 退出拖动、下使能、断开。
先退出其他控制程序。负载包括夹爪、转接板、额外指尖等整个末端装配。
"""
from pathlib import Path
import math
import sys
import time

# -------------------- 直接修改这里 --------------------
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"

# 左臂按当前装配估计：总质量约 1 kg，重心沿法兰 +Z 距法兰原点 0.1 m。
# 这里的 0.1 m 按“重心距离”处理，不是夹爪尖端/TCP 的距离；侧装无需取反。
LEFT_MASS_KG = 1.5  # 当前空夹爪装配约 1 kg；0.1 是重心距离(m)，不是负载质量(kg)
LEFT_COG_M = [0.0, 0.0, 0.1]  # 法兰坐标下的重心 [x, y, z]，m；假定横向偏心为零
# 此向量固定在法兰系；不要乘 baseFrame 旋转，也不要加 TCP 偏移。
# 仅当实际重心位于法兰 +Z 方向 100 mm 时成立；距离相同但方向不同须改对应分量。
# 粗估为沿法兰 X/Y/Z 的 0.16×0.07×0.18 m 均匀长方体，Ixx=m*(Ly²+Lz²)/12 等。
# 以下是绕重心的惯量，kg·m²；不是厂家实测值，不重复加上重心偏移的 m*d²。
LEFT_INERTIA_KGM2 = [0.0031, 0.0048, 0.0025]
# 右臂沿用现有独立参数；这些数值不表示左侧夹爪的负载。
RIGHT_MASS_KG = 0.01  # 右臂总负载质量，kg
RIGHT_COG_M = [0, 0, 0]  # 右臂重心 [x, y, z]，相对本臂法兰，m
RIGHT_INERTIA_KGM2 = [0, 0, 0]  # 右臂 [Ix, Iy, Iz]，kg·m²

FREE_DRAG = False  # False：按末端拖动键；True：免按键拖动
STATE_TIMEOUT = 5.0
POLL_SECONDS = 0.1  # 仅状态监测周期，重力补偿由控制器执行
STILL_SPEED = 0.01  # rad/s，关节速度反馈的静止容差
STILL_SECONDS = 0.3
DRAG_DIAGNOSTICS = True  # 打印两臂按键/使能变化和新日志，不改变拖动控制
LOG_POLL_SECONDS = 2.0  # 控制器日志查询间隔，不是运动周期
DRAG_START_MARGIN_DEG = 10.0  # 本脚本启动余量，不代表控制器 41464 的精确触发阈值

SDK_ROOT = Path(__file__).resolve().parents[1] / "xcoresdk_python-v0.7.1.ar_6"
sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk


def check(ec, label):
    if ec.get("ec") != 0:
        raise RuntimeError(f"{label}: {ec}")


def make_load(mass, cog, inertia, label):
    """仅检查输入、构造 SDK 数据对象；不连接实机。"""
    if mass is None or cog is None or inertia is None:
        raise ValueError(f"{label}：请先填写顶部 MASS_KG、COG_M、INERTIA_KGM2；负载参数不完整")
    if not math.isfinite(mass) or mass <= 0:
        raise ValueError(f"{label}质量必须为正的有限数值，单位 kg")
    if len(cog) != 3 or not all(math.isfinite(v) for v in cog):
        raise ValueError(f"{label}重心必须为三个有限数值，单位 m")
    if len(inertia) != 3 or not all(math.isfinite(v) and v >= 0 for v in inertia):
        raise ValueError(f"{label}惯量必须为三个非负有限数值，单位 kg·m²")
    if any(inertia[i] > sum(inertia[j] for j in range(3) if j != i) + 1e-12 for i in range(3)):
        raise ValueError(f"{label}惯量不满足物理约束：任一分量不能大于另外两项之和")
    return sdk.Load(float(mass), list(cog), list(inertia))  # SDK：负载数据，不是运动指令


def wait_state(read, allowed, ec, label):
    deadline, actual = time.monotonic() + STATE_TIMEOUT, None
    while time.monotonic() < deadline:
        actual = read(ec);
        check(ec, label)
        if actual in allowed:
            return actual
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"{label} 超时：实际 {actual}，期望 {allowed}")


def wait_off_still(robot, ec, label):
    deadline, stable = time.monotonic() + STATE_TIMEOUT, None
    while time.monotonic() < deadline:
        power = robot.powerState(ec);
        check(ec, label + " powerState")
        dq = robot.jointVel(ec);
        check(ec, label + " jointVel")
        if len(dq) != 7 or not all(math.isfinite(v) for v in dq):
            raise RuntimeError(f"{label}关节速度反馈无效：{dq}")
        now = time.monotonic()
        if power == sdk.PowerState.off and max(abs(v) for v in dq) <= STILL_SPEED:
            stable = now if stable is None else stable
            if now - stable >= STILL_SECONDS:
                return
        else:
            stable = None
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"{label}未确认下使能且持续静止")


def show_load(load, label):
    print(f"{label}：mass={load.mass} kg，cog={list(load.cog)} m，"
          f"inertia={list(load.inertia)} kg·m²", flush=True)


def verify_toolset(actual, expected, label):
    """核对负载确实写入，且原来的 TCP、参考坐标没有被覆盖。"""
    for field, tolerance in (("mass", 1e-6), ("cog", 1e-6), ("inertia", 1e-8)):
        a, b = getattr(actual.load, field), getattr(expected.load, field)
        a, b = ([a], [b]) if field == "mass" else (list(a), list(b))
        if len(a) != len(b) or not all(math.isclose(x, y, rel_tol=1e-5, abs_tol=tolerance) for x, y in zip(a, b)):
            raise RuntimeError(f"{label}负载读回不一致：{field} 实际 {a}，期望 {b}；不启动拖动")
    for name in ("end", "ref"):
        a, b = getattr(actual, name), getattr(expected, name)
        if (not all(math.isclose(x, y, abs_tol=1e-6) for x, y in zip(a.trans, b.trans))
                or not all(abs(math.remainder(x - y, 2 * math.pi)) <= 1e-6 for x, y in zip(a.rpy, b.rpy))):
            raise RuntimeError(f"{label} {name} 坐标读回发生变化；不启动拖动")
    show_load(actual.load, label + "负载已读回确认")


def inspect_drag_limits(robot, label):
    """只读检查；SDK 返回 rad，显示为度，不改限位或下发恢复运动。"""
    ec = {}
    q = list(robot.jointPos(ec))
    check(ec, label + "读取关节位置")
    limits = sdk.PyTypeVectorArrayDouble2()
    enabled = robot.getSoftLimit(limits, ec)
    check(ec, label + "读取软限位")
    bounds = limits.content()
    if (len(q) != 7 or not all(math.isfinite(v) for v in q)
            or len(bounds) != 7 or any(len(pair) != 2 or not all(math.isfinite(v) for v in pair)
                                      or pair[0] >= pair[1] for pair in bounds)):
        raise RuntimeError(f"{label}关节位置/限位反馈无效，不能检查拖动条件")
    issues = []
    print(f"{label}拖动限位检查：软限位启用={enabled}；角度单位=度；"
          f"脚本启动余量={DRAG_START_MARGIN_DEG:g}°", flush=True)
    if not enabled:
        issues.append("软限位未启用，读回范围不能作为有效保护范围；请在 RobotAssist 核对")
    for i, (position, (lower, upper)) in enumerate(zip(q, bounds), 1):
        position, lower, upper = map(math.degrees, (position, lower, upper))
        width = upper - lower
        low_gap, high_gap = position - lower, upper - position
        print(f"  J{i}: 当前={position:.2f}°，范围=[{lower:.2f}, {upper:.2f}]°，"
              f"宽度={width:.2f}°，距下限={low_gap:.2f}°，距上限={high_gap:.2f}°", flush=True)
        if enabled:
            if width < 25.0 - 1e-9:
                issues.append(f"J{i} 限位范围不足 25°（{width:.2f}°），需核对限位配置")
            if min(low_gap, high_gap) <= DRAG_START_MARGIN_DEG:
                side = "下限" if low_gap <= high_gap else "上限"
                issues.append(f"J{i} 靠近或超出{side}，余量 {min(low_gap, high_gap):.2f}°；"
                              "需现场确认路径后用示教器关节点动远离该限位")
    return issues


def report_drag_logs(robot, label, cache, *, strict=False):
    """SDK：读取日志，不清错；查询失败不覆盖原来的拖动状态/错误。"""
    try:
        ec = {}
        logs = robot.queryControllerLog(10, set(), ec)
        check(ec, label + "读取日志")
        previous = cache.get("logs", set())
        current = set(previous)
        new_logs = []
        if "logs" not in cache:
            print(f"{label}最近日志（含历史记录，请按时间对应本次按键）：", flush=True)
        for log in logs:
            key = (log.timestamp, log.id, log.content, log.repair)
            current.add(key)
            if key not in previous:
                new_logs.append(log)
                print(f"{label} [{log.timestamp}] ID={log.id}：{log.content}；建议：{log.repair}", flush=True)
        cache["logs"] = current
        return new_logs
    except Exception as exc:
        if strict:
            raise RuntimeError(f"{label}无法监控拖动拒绝日志：{exc}") from exc
        print(f"{label}日志接口不可用：{exc}；可在 RobotAssist 查看日志。", flush=True)
        return []


def check_drag_logs(robot, label, cache):
    """开启前先建立历史基线；运行中的 41464 即使 operation=drag 也算失败。"""
    now = time.monotonic()
    if now < cache.get("next_log", 0.0):
        return
    logs = report_drag_logs(robot, label, cache, strict=True)
    cache["next_log"] = now + LOG_POLL_SECONDS
    if any(str(log.id) == "41464" for log in logs):
        cache["limit_failure"] = True
        raise RuntimeError(f"{label}本次拖动被关节限位拒绝（41464）；退出两臂拖动。"
                           "需核对限位范围并在现场用示教器调整关节角度后重试。")


def report_drag_observation(robot, label, state, mode, power, cache):
    """仅观察控制器反馈；不能用按键读数替代机械臂使能条件。"""
    keys = None
    if not cache.get("keys_unavailable"):
        try:
            ec = {}
            keypad = robot.getKeypadState(ec)  # SDK：读取末端按键原始值
            check(ec, label + "读取末端按键")
            keys = tuple(bool(getattr(keypad, f"key{i}_state")) for i in range(1, 8))
        except Exception as exc:
            cache["keys_unavailable"] = True
            print(f"{label}按键反馈不可用：{exc}；不能据此判定按钮损坏，继续监控状态。", flush=True)
    snapshot = (state, mode, power, keys)
    if cache.get("snapshot") != snapshot:
        print(f"拖动观察 {label}：operation={state}，mode={mode}，power={power}，"
              f"keys(原始1～7)={keys}", flush=True)
        cache["snapshot"] = snapshot


def run():
    # 两臂参数在创建机器人句柄前全部检查；未填参数不会连接、清错或开启拖动。
    left_load = make_load(LEFT_MASS_KG, LEFT_COG_M, LEFT_INERTIA_KGM2, "左臂")
    right_load = make_load(RIGHT_MASS_KG, RIGHT_COG_M, RIGHT_INERTIA_KGM2, "右臂")
    if LEFT_IP == RIGHT_IP or LOCAL_IP in (LEFT_IP, RIGHT_IP):
        raise ValueError("左右臂与本机 IP 不能重复")
    if (not all(math.isfinite(v) and v > 0 for v in (STATE_TIMEOUT, POLL_SECONDS, STILL_SPEED, STILL_SECONDS, LOG_POLL_SECONDS, DRAG_START_MARGIN_DEG))
            or STILL_SECONDS >= STATE_TIMEOUT):
        raise ValueError("时间/速度容差须为正有限值，静止确认时间须小于超时")

    left_robot = sdk.ArRobot()  # SDK：左臂独立句柄
    right_robot = sdk.ArRobot()  # SDK：右臂独立句柄
    left_ec, right_ec = {}, {}
    left_connected = right_connected = left_drag = right_drag = False
    observations = {"左臂": {}, "右臂": {}}
    failed = False
    print("请先退出其他控制程序；即将设置两臂负载并开启拖动。", flush=True)
    try:
        # 1. SDK：连接左右臂。
        left_robot.connectToRobot(LEFT_IP, LOCAL_IP);
        left_connected = True
        right_robot.connectToRobot(RIGHT_IP, LOCAL_IP);
        right_connected = True

        # 2. SDK：先下使能、确认静止，再清错并退出残留 RT 模式。
        left_robot.setPowerState(False, left_ec);
        check(left_ec, "左臂下使能")
        right_robot.setPowerState(False, right_ec);
        check(right_ec, "右臂下使能")
        wait_off_still(left_robot, left_ec, "左臂")
        wait_off_still(right_robot, right_ec, "右臂")
        left_robot.clearServoAlarm(left_ec);
        check(left_ec, "左臂清错")
        right_robot.clearServoAlarm(right_ec);
        check(right_ec, "右臂清错")
        left_robot.setMotionControlMode(sdk.MotionControlMode.Idle, left_ec);
        check(left_ec, "左臂退出旧模式")
        right_robot.setMotionControlMode(sdk.MotionControlMode.Idle, right_ec);
        check(right_ec, "右臂退出旧模式")
        wait_state(left_robot.operationState, (sdk.OperationState.idle,), left_ec, "左臂 idle")
        wait_state(right_robot.operationState, (sdk.OperationState.idle,), right_ec, "右臂 idle")

        # 3. SDK：普通命令模式 + 手动模式，给内置拖动使用。
        left_robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, left_ec);
        check(left_ec, "左臂 NRT")
        right_robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, right_ec);
        check(right_ec, "右臂 NRT")
        left_robot.setOperateMode(sdk.OperateMode.manual, left_ec);
        check(left_ec, "左臂手动模式")
        right_robot.setOperateMode(sdk.OperateMode.manual, right_ec);
        check(right_ec, "右臂手动模式")
        wait_state(left_robot.operateMode, (sdk.OperateMode.manual,), left_ec, "左臂手动模式")
        wait_state(right_robot.operateMode, (sdk.OperateMode.manual,), right_ec, "右臂手动模式")

        # 任意一臂不满足启动检查，两臂都不开启；不自动放宽限位或移动到预设姿态。
        issues = []
        for robot, label in ((left_robot, "左臂"), (right_robot, "右臂")):
            issues.extend(f"{label} {issue}" for issue in inspect_drag_limits(robot, label))
        if issues:
            raise RuntimeError("拖动启动检查未通过：\n" + "\n".join(issues))

        # 4. SDK：查询当前工具组，只替换 load，保留各臂原来的 TCP(end)、参考系(ref)。
        left_tool = left_robot.toolset(left_ec);
        check(left_ec, "左臂读取工具组")
        right_tool = right_robot.toolset(right_ec);
        check(right_ec, "右臂读取工具组")
        show_load(left_tool.load, "左臂原负载")
        show_load(right_tool.load, "右臂原负载")
        left_base = left_robot.baseFrame(left_ec);
        check(left_ec, "左臂基坐标")
        right_base = right_robot.baseFrame(right_ec);
        check(right_ec, "右臂基坐标")
        print(f"控制器基坐标（供核对，不修改）：左={list(left_base)}；右={list(right_base)}", flush=True)
        left_tool.load = left_load
        right_tool.load = right_load
        left_robot.setToolset(left_tool, left_ec);
        check(left_ec, "左臂设置负载")
        right_robot.setToolset(right_tool, right_ec);
        check(right_ec, "右臂设置负载")

        # 5. SDK：两臂都读回验证成功，才允许任意一臂开启拖动。
        left_actual = left_robot.toolset(left_ec);
        check(left_ec, "左臂读回工具组")
        right_actual = right_robot.toolset(right_ec);
        check(right_ec, "右臂读回工具组")
        verify_toolset(left_actual, left_tool, "左臂")
        verify_toolset(right_actual, right_tool, "右臂")
        wait_off_still(left_robot, left_ec, "左臂拖动前")
        wait_off_still(right_robot, right_ec, "右臂拖动前")
        wait_state(left_robot.operationState, (sdk.OperationState.idle,), left_ec, "左臂拖动前")
        wait_state(right_robot.operationState, (sdk.OperationState.idle,), right_ec, "右臂拖动前")

        # 6. SDK：轴空间自由拖动。控制器内部使用负载模型，不从 Python 发重力力矩。
        # 开启前保持手动、下使能；enableDrag 自行处理拖动使能，不先 setPowerState(True)。
        # 在 enableDrag 前记住已有日志，防止把历史 41464 当成本次失败。
        for robot, label in ((left_robot, "左臂"), (right_robot, "右臂")):
            report_drag_logs(robot, label, observations[label], strict=True)
        left_drag = True
        left_robot.enableDrag(0, 2, left_ec, FREE_DRAG);
        check(left_ec, "左臂开启拖动")
        right_drag = True
        right_robot.enableDrag(0, 2, right_ec, FREE_DRAG);
        check(right_ec, "右臂开启拖动")
        allowed = (sdk.OperationState.drag, sdk.OperationState.rtControlling)
        wait_state(left_robot.operationState, allowed, left_ec, "左臂开启拖动后")
        wait_state(right_robot.operationState, allowed, right_ec, "右臂开启拖动后")
        print("负载已配置，双臂拖动指令已接受；实际补偿效果需现场验证。", flush=True)
        print("免按键直接拖动；Ctrl+C 退出。" if FREE_DRAG else "按住各臂末端拖动键进行拖动；Ctrl+C 退出。", flush=True)
        if DRAG_DIAGNOSTICS:
            print("观察按住/松开时两臂 keys、power 是否变化；按键编号的 AR 适配需现场核对。\n"
                  "drag/rtControlling 只表明已接受拖动模式，不证明当前按钮已触发或抱闸已释放。", flush=True)
        while True:
            time.sleep(POLL_SECONDS)
            for robot, ec, label in ((left_robot, left_ec, "左臂"), (right_robot, right_ec, "右臂")):
                state = robot.operationState(ec);
                check(ec, label + "运行状态")
                mode = robot.operateMode(ec);
                check(ec, label + "操作模式")
                power = robot.powerState(ec);
                check(ec, label + "电源状态")
                if state not in allowed or mode != sdk.OperateMode.manual or power not in (sdk.PowerState.off, sdk.PowerState.on):
                    raise RuntimeError(f"{label}拖动状态改变：{state}/{mode}/{power}")
                check_drag_logs(robot, label, observations[label])
                if DRAG_DIAGNOSTICS:
                    report_drag_observation(robot, label, state, mode, power, observations[label])
    except KeyboardInterrupt:
        print("\n退出拖动……")
    except Exception:
        failed = True
        raise
    finally:
        errors = []
        # 7. 先向两臂都发退出/下使能请求，再等待；单臂失败不跳过另一臂清理。
        for label, robot, ec, connected, requested in (
                ("左臂", left_robot, left_ec, left_connected, left_drag),
                ("右臂", right_robot, right_ec, right_connected, right_drag)):
            if not connected:
                continue
            if requested:
                try:
                    robot.disableDrag(ec);
                    check(ec, label + "关闭拖动")
                except Exception as exc:
                    errors.append(f"{label} disableDrag: {exc}")
            try:
                robot.setPowerState(False, ec);
                check(ec, label + "下使能")
            except Exception as exc:
                errors.append(f"{label} setPowerState: {exc}")
        for label, robot, ec, connected in (
                ("左臂", left_robot, left_ec, left_connected), ("右臂", right_robot, right_ec, right_connected)):
            if not connected:
                continue
            try:
                wait_off_still(robot, ec, label)
                robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec);
                check(ec, label + "退出模式")
                wait_state(robot.operationState, (sdk.OperationState.idle,), ec, label + "退出模式")
                print(f"{label}已确认下使能、静止、idle。", flush=True)
            except Exception as exc:
                errors.append(f"{label} 状态确认: {exc}")
            if observations[label].get("limit_failure"):
                # 已向两臂发送退出/下使能后再读详细诊断，不延迟停止请求。
                try:
                    for issue in inspect_drag_limits(robot, label):
                        print(f"{label}：{issue}", flush=True)
                except Exception as exc:
                    print(f"{label}限位诊断失败：{exc}", flush=True)
            if failed and DRAG_DIAGNOSTICS:
                # 故障时先请求两臂退出/下使能，再读日志，不让诊断延迟停止请求。
                report_drag_logs(robot, label, observations[label])
            try:
                robot.disconnectFromRobot(ec);
                check(ec, label + "断开")
            except Exception as exc:
                errors.append(f"{label} 断开: {exc}")
        if errors:
            print("清理未全部完成：\n" + "\n".join(errors), file=sys.stderr, flush=True)
            if not failed:
                raise RuntimeError("双臂退出清理存在失败，见上方详情")
        # 不自动把负载改回旧值/零值；工具仍安装在机器人上。


if __name__ == "__main__":
    run()

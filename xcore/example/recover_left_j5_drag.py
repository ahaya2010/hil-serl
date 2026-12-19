"""左臂 J5 上限恢复：回车一次向内 Jog 1°，退回后接续双臂按键拖动。

运行会连接实机。先退出其他控制程序，现场确认 J5 负方向运动路径。
保持现有限位；不支持向内 Jog 的固件/安全状态会报错退出，不强制恢复。
IP、负载沿用同目录 dual_arm_drag_payload.py。恢复阶段只连接左臂。
"""
import math
import sys
import time

import dual_arm_drag_payload as drag

sdk = drag.sdk
J5 = 4  # SDK 轴编号从 0 开始
JOG_RATE = 0.01
STEP_DEG = 5.0
RETURN_MARGIN_DEG = 15.0
MAX_INITIAL_EXCESS_DEG = 0.5  # 仅处理上限附近/轻微超限，非机械解锁程序
POSITION_TOL_DEG = 0.05
OTHER_JOINT_TOL_DEG = 0.2
JOG_TIMEOUT = 8.0
POLL_SECONDS = 0.05


def read_position(robot, ec):
    q = list(robot.jointPos(ec))
    drag.check(ec, "左臂读取关节角")
    if len(q) != 7 or not all(math.isfinite(v) for v in q):
        raise RuntimeError(f"左臂关节反馈无效：{q}")
    return q


def read_limits(robot, ec):
    output = sdk.PyTypeVectorArrayDouble2()
    enabled = robot.getSoftLimit(output, ec)
    drag.check(ec, "左臂读取软限位")
    bounds = output.content()
    if (not enabled or len(bounds) != 7
            or any(len(pair) != 2 or not all(math.isfinite(v) for v in pair)
                   or pair[0] >= pair[1] for pair in bounds)):
        raise RuntimeError("软限位未启用或限位反馈无效；不能执行单轴恢复")
    return [list(pair) for pair in bounds]


def recovery_target(q, bounds):
    """只允许 J5 上限向内恢复；返回实时上限减去 15°，不使用旧关节目标。"""
    for i, (position, (lower, upper)) in enumerate(zip(q, bounds)):
        if upper - lower < math.radians(25) - 1e-9:
            raise RuntimeError(f"J{i + 1} 限位宽度不足 25°，先核对配置")
        if i != J5 and min(position - lower, upper - position) <= math.radians(drag.DRAG_START_MARGIN_DEG):
            raise RuntimeError(f"J{i + 1} 也靠近或超出限位，本脚本只处理左臂 J5 上限")
    lower, upper = bounds[J5]
    target = upper - math.radians(RETURN_MARGIN_DEG)
    if target - lower <= math.radians(drag.DRAG_START_MARGIN_DEG):
        raise RuntimeError("J5 范围不足以提供恢复余量")
    if q[J5] > upper + math.radians(MAX_INITIAL_EXCESS_DEG):
        raise RuntimeError("J5 超过上限多于 0.5°，超出此脚本处理范围，请按厂家流程恢复")
    if q[J5] - lower <= math.radians(drag.DRAG_START_MARGIN_DEG):
        raise RuntimeError("J5 靠近下限，不能向负方向恢复")
    return target


def check_other_joints(q, reference):
    for i in range(7):
        if i != J5 and abs(q[i] - reference[i]) > math.radians(OTHER_JOINT_TOL_DEG):
            raise RuntimeError(f"左臂 J{i + 1} 意外变化，停止 J5 恢复")


def jog_one_step(robot, ec, before, step_deg):
    """有限角度 Jog，任何退出路径先 stop 再下使能，禁止持续 Jog。"""
    target = before[J5] - math.radians(step_deg)
    failed = False
    try:
        mode = robot.operateMode(ec)
        drag.check(ec, "左臂点动前模式")
        state = robot.operationState(ec)
        drag.check(ec, "左臂点动前状态")
        if mode != sdk.OperateMode.manual or state != sdk.OperationState.idle:
            raise RuntimeError("点动前必须为 manual/idle")
        robot.setPowerState(True, ec)
        drag.check(ec, "左臂恢复上使能（需满足现场手动使能条件）")
        drag.wait_state(robot.powerState, (sdk.PowerState.on,), ec, "左臂恢复上使能")
        # step 单位是度；J5 index=4；False 表示关节角减小。
        robot.startJog(sdk.JogOptSpace.jointSpace, JOG_RATE, step_deg, J5, False, ec)
        drag.check(ec, "左臂 J5 向内 Jog；若控制器拒绝，需使用示教器/厂家恢复流程")
        deadline, stable = time.monotonic() + JOG_TIMEOUT, None
        while time.monotonic() < deadline:
            q = read_position(robot, ec)
            check_other_joints(q, before)
            if q[J5] > before[J5] + math.radians(POSITION_TOL_DEG):
                raise RuntimeError("J5 向上限方向运动，立即停止")
            if q[J5] < target - math.radians(OTHER_JOINT_TOL_DEG):
                raise RuntimeError("J5 超过本步预期位移，立即停止")
            power = robot.powerState(ec)
            drag.check(ec, "左臂点动电源")
            mode = robot.operateMode(ec)
            drag.check(ec, "左臂点动模式")
            state = robot.operationState(ec)
            drag.check(ec, "左臂点动状态")
            if (power != sdk.PowerState.on or mode != sdk.OperateMode.manual
                    or state not in (sdk.OperationState.jog, sdk.OperationState.jogging, sdk.OperationState.idle)):
                raise RuntimeError(f"点动状态改变：{state}/{mode}/{power}")
            dq = list(robot.jointVel(ec))
            drag.check(ec, "左臂点动速度")
            if len(dq) != 7 or not all(math.isfinite(v) for v in dq):
                raise RuntimeError("点动速度反馈无效")
            now = time.monotonic()
            if abs(q[J5] - target) <= math.radians(POSITION_TOL_DEG) and max(abs(v) for v in dq) <= drag.STILL_SPEED:
                stable = now if stable is None else stable
                if now - stable >= drag.STILL_SECONDS:
                    break
            else:
                stable = None
            time.sleep(POLL_SECONDS)
        else:
            raise TimeoutError("J5 未在限定时间内完成本步；不重试或增大步长")
    except BaseException:
        failed = True
        raise
    finally:
        errors = []
        # SDK 要求即使有限步长已走完，也必须 stop 结束 Jog 状态。
        for action, label in ((lambda: robot.stop(ec), "停止 Jog"),
                              (lambda: robot.setPowerState(False, ec), "下使能")):
            try:
                action()
                drag.check(ec, label)
            except Exception as exc:
                errors.append(f"{label}: {exc}")
        if errors:
            print("；".join(errors), file=sys.stderr, flush=True)
            if not failed:
                raise RuntimeError("点动退出失败；停止后续操作")
    drag.wait_off_still(robot, ec, "左臂单步结束")
    drag.wait_state(robot.operationState, (sdk.OperationState.idle,), ec, "左臂单步 idle")
    q = read_position(robot, ec)
    check_other_joints(q, before)
    if abs(q[J5] - target) > math.radians(POSITION_TOL_DEG):
        raise RuntimeError("下使能后 J5 未保持本步目标；停止后续恢复")
    return q


def recover_left():
    # 复用原拖动脚本的实机配置，不改质量、TCP 或限位。
    payload = drag.make_load(drag.LEFT_MASS_KG, drag.LEFT_COG_M, drag.LEFT_INERTIA_KGM2, "左臂")
    if RETURN_MARGIN_DEG <= drag.DRAG_START_MARGIN_DEG + POSITION_TOL_DEG:
        raise ValueError("恢复余量必须大于拖动启动余量")
    robot, ec = sdk.ArRobot(), {}
    connected = failed = False
    try:
        robot.connectToRobot(drag.LEFT_IP, drag.LOCAL_IP)
        connected = True
        state = robot.operationState(ec)
        drag.check(ec, "左臂恢复初始状态")
        if state == sdk.OperationState.drag:
            robot.disableDrag(ec)
            drag.check(ec, "左臂退出拖动")
        robot.setPowerState(False, ec)
        drag.check(ec, "左臂准备下使能")
        drag.wait_off_still(robot, ec, "左臂恢复准备")
        robot.clearServoAlarm(ec)
        drag.check(ec, "左臂清伺服报警")
        robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec)
        drag.check(ec, "左臂退出旧模式")
        drag.wait_state(robot.operationState, (sdk.OperationState.idle,), ec, "左臂恢复 idle")
        robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec)
        drag.check(ec, "左臂 NRT")
        robot.setOperateMode(sdk.OperateMode.manual, ec)
        drag.check(ec, "左臂手动模式")
        drag.wait_state(robot.operateMode, (sdk.OperateMode.manual,), ec, "左臂手动模式")
        robot.moveReset(ec)
        drag.check(ec, "左臂清空旧运动缓存")

        bounds = read_limits(robot, ec)
        initial = read_position(robot, ec)
        target = recovery_target(initial, bounds)
        print(f"左臂 J5={math.degrees(initial[J5]):.3f}°，上限={math.degrees(bounds[J5][1]):.3f}°；"
              f"向负方向逐步退到约 {math.degrees(target):.3f}°。", flush=True)
        print("每回车一次只 Jog 最多 1°（1% 速度）；每步停止、下使能。q 或 Ctrl+C 退出。\n"
              "确认 J5 负方向的机械臂/工具运动路径无碰撞，满足现场手动使能条件；点动时不要手拉。\n"
              "达到余量后将断开恢复连接，启动原双臂按键拖动。", flush=True)
        tool = robot.toolset(ec)
        drag.check(ec, "左臂读取工具组")
        tool.load = payload
        robot.setToolset(tool, ec)
        drag.check(ec, "左臂设置负载")
        actual = robot.toolset(ec)
        drag.check(ec, "左臂负载读回")
        drag.verify_toolset(actual, tool, "左臂恢复")
        q = initial
        while q[J5] > target + math.radians(POSITION_TOL_DEG):
            step = min(STEP_DEG, math.degrees(q[J5] - target))
            command = input(f"J5 {math.degrees(q[J5]):.3f}° → {math.degrees(q[J5]) - step:.3f}°：回车点动 / q退出：").strip().lower()
            if command == "q":
                return False
            if command:
                continue
            drag.wait_off_still(robot, ec, "左臂点动前")
            before = read_position(robot, ec)
            if read_limits(robot, ec) != bounds:
                raise RuntimeError("等待输入期间限位配置改变，停止恢复")
            if max(abs(a - b) for a, b in zip(before, q)) > math.radians(POSITION_TOL_DEG):
                raise RuntimeError("等待输入期间关节位置改变，停止恢复")
            q = jog_one_step(robot, ec, before, step)
            check_other_joints(q, initial)
        if read_limits(robot, ec) != bounds:
            raise RuntimeError("恢复后限位配置改变，停止后续拖动")
        issues = drag.inspect_drag_limits(robot, "左臂恢复后")
        if issues:
            raise RuntimeError("恢复后未通过拖动预检：" + "；".join(issues))
        return True
    except BaseException:
        failed = True
        raise
    finally:
        if connected:
            errors = []
            # 独立尝试停止、下使能、断开，避免 stop 失败跳过下使能。
            for action, label in ((lambda: robot.stop(ec), "结束停止"),
                                  (lambda: robot.setPowerState(False, ec), "结束下使能")):
                try:
                    action()
                    drag.check(ec, label)
                except Exception as exc:
                    errors.append(f"{label}: {exc}")
            try:
                drag.wait_off_still(robot, ec, "左臂恢复结束")
                robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec)
                drag.check(ec, "左臂结束退出模式")
                drag.wait_state(robot.operationState, (sdk.OperationState.idle,), ec, "左臂结束 idle")
            except Exception as exc:
                errors.append(f"结束状态确认: {exc}")
            if failed:
                drag.report_drag_logs(robot, "左臂恢复", {})
            try:
                robot.disconnectFromRobot(ec)
                drag.check(ec, "左臂恢复断开")
            except Exception as exc:
                errors.append(f"断开: {exc}")
            if errors:
                print("恢复清理未完成：" + "；".join(errors), file=sys.stderr, flush=True)
                if not failed:
                    raise RuntimeError("恢复清理失败，不进入拖动")


def run():
    print("先退出其他控制程序。恢复阶段只操作左臂 J5，输入回车才点动。", flush=True)
    try:
        ready = recover_left()
    except (KeyboardInterrupt, EOFError):
        print("\n恢复已中止，未进入拖动。", flush=True)
        return
    if ready:
        print("左臂恢复完成，接续双臂按键拖动；按住各臂末端拖动键，Ctrl+C 退出。", flush=True)
        drag.FREE_DRAG = False
        drag.run()


if __name__ == "__main__":
    run()

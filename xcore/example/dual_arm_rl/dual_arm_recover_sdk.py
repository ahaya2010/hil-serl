"""AR 双臂清错与模式恢复；运行即连接实机，完成后下使能、手动、idle、断开。
提取自 dual_arm_drag_sdk.py；先退出遥操作/轨迹/拖动程序，不下发运动目标。
"""
from pathlib import Path
import math
import sys
import time

RUN_ROBOT = False  # 迁移副本默认不连接实机；运行前修改为 True
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"
RECOVER_RT_ERRORS = True  # True：额外进入 RT 模式调用 automaticErrorRecovery，再退出
STATE_TIMEOUT = 5.0
POLL_SECONDS = 0.1
STILL_SPEED = 0.01  # rad/s，关节速度反馈的静止容差
STILL_SECONDS = 0.3  # 连续静止确认时间，秒

SDK_ROOT = Path(__file__).resolve().parent / "sdk"
sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk


def check(ec, label):
    if ec.get("ec") != 0:
        raise RuntimeError(f"{label}: {ec}")


def wait_state(read_state, expected, ec, label):
    deadline, actual = time.monotonic() + STATE_TIMEOUT, None
    while time.monotonic() < deadline:
        actual = read_state(ec);
        check(ec, label)
        if actual == expected:
            return
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"{label} 超时：预期 {expected}，实际 {actual}")


def wait_off_still(robot, ec, label):
    """沿用拖动脚本：确认下使能且连续静止，才允许复位模式。"""
    deadline, stable = time.monotonic() + STATE_TIMEOUT, None
    power, dq = None, []
    while time.monotonic() < deadline:
        power = robot.powerState(ec);
        check(ec, label + " powerState")
        dq = robot.jointVel(ec);
        check(ec, label + " jointVel")
        if len(dq) != 7 or not all(math.isfinite(v) for v in dq):
            raise RuntimeError(f"{label} 关节速度反馈无效：{dq}")
        now = time.monotonic()
        if power == sdk.PowerState.off and max(abs(v) for v in dq) <= STILL_SPEED:
            stable = now if stable is None else stable
            if now - stable >= STILL_SECONDS:
                return
        else:
            stable = None
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"{label} 未确认下使能且持续静止：power={power}, dq={dq}")


def recover(robot, ip, ec, label):
    """单臂的直接 SDK 调用流程；左右句柄独立使用同一段指令。"""
    connected, failed = False, False
    try:
        robot.connectToRobot(ip, LOCAL_IP)  # SDK：连接，不下发目标
        connected = True
        state = robot.operationState(ec);
        check(ec, label + " operationState")
        print(f"{label} {ip} 连接后：{state}", flush=True)

        if state == sdk.OperationState.drag:
            robot.disableDrag(ec);
            check(ec, label + "关闭拖动")  # SDK：退出明确的普通拖动状态
        # rtControlling 可能是残留 RT 控制或 RT 拖动，统一在下使能静止后切 Idle。
        robot.setPowerState(False, ec);
        check(ec, label + "下使能")
        wait_off_still(robot, ec, label)

        # SDK：清伺服报警放在等待 idle 之前，避免报警状态阻断后续恢复。
        robot.clearServoAlarm(ec);
        check(ec, label + "清除伺服报警")
        robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec);
        check(ec, label + "退出旧模式")
        wait_state(robot.operationState, sdk.OperationState.idle, ec, label + "退出旧模式")

        # SDK：进入普通命令模式、手动模式，再清空旧的 SDK 运动队列。
        robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec);
        check(ec, label + "普通命令模式")
        robot.setOperateMode(sdk.OperateMode.manual, ec);
        check(ec, label + "手动模式")
        wait_state(robot.operateMode, sdk.OperateMode.manual, ec, label + "手动模式")
        robot.moveReset(ec);
        check(ec, label + "清空运动缓存")  # 不会启动或继续队列

        if RECOVER_RT_ERRORS:
            # 可选 SDK 实时错误恢复；不启动回调、不调用 startMove/ServoJ、不上使能。
            robot.setOperateMode(sdk.OperateMode.automatic, ec);
            check(ec, label + "自动模式")
            wait_state(robot.operateMode, sdk.OperateMode.automatic, ec, label + "自动模式")
            robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, ec);
            check(ec, label + "实时命令模式")
            rt = robot.getRtMotionController()
            rt.automaticErrorRecovery(ec);
            check(ec, label + "实时错误恢复")
    except BaseException:
        failed = True
        raise
    finally:
        if connected:
            errors = []
            try:
                # 即使清错失败，也请求下使能；只有确认静止后才继续切换模式。
                robot.setPowerState(False, ec);
                check(ec, label + "结束下使能")
                wait_off_still(robot, ec, label + "结束")
                robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec);
                check(ec, label + "结束退出模式")
                wait_state(robot.operationState, sdk.OperationState.idle, ec, label + "结束退出模式")
                robot.setOperateMode(sdk.OperateMode.manual, ec);
                check(ec, label + "结束手动模式")
                wait_state(robot.operateMode, sdk.OperateMode.manual, ec, label + "结束手动模式")
                wait_off_still(robot, ec, label + "最终")
            except Exception as exc:
                errors.append(f"状态恢复: {exc}")
            try:
                robot.disconnectFromRobot(ec);
                check(ec, label + "断开")  # SDK：释放连接
            except Exception as exc:
                errors.append(f"断开: {exc}")
            if errors:
                message = f"{label} 清理未完成：" + "; ".join(errors)
                print(message, file=sys.stderr, flush=True)
                if not failed:
                    raise RuntimeError(message)
    print(f"{label} 恢复流程成功；断开前确认下使能、静止、manual、idle。", flush=True)


def run():
    if LEFT_IP == RIGHT_IP or LOCAL_IP in (LEFT_IP, RIGHT_IP):
        raise ValueError("左右臂 IP 与本机 IP 必须互不相同")
    if not all(math.isfinite(v) and v > 0 for v in
               (STATE_TIMEOUT, POLL_SECONDS, STILL_SPEED, STILL_SECONDS)) or STILL_SECONDS >= STATE_TIMEOUT:
        raise ValueError("时间/速度容差须为正有限值，静止确认时间须小于超时")
    left_robot = sdk.ArRobot()  # 左臂独立句柄
    right_robot = sdk.ArRobot()  # 右臂独立句柄
    left_ec, right_ec = {}, {}
    errors = []
    print("请先退出 SpaceMouse、轨迹及拖动程序；将依次清错、恢复双臂，完成后保持下使能。")
    try:
        recover(left_robot, LEFT_IP, left_ec, "左臂")
    except Exception as exc:
        errors.append(f"左臂: {exc}")
        print(errors[-1], file=sys.stderr, flush=True)
    try:
        recover(right_robot, RIGHT_IP, right_ec, "右臂")
    except Exception as exc:
        errors.append(f"右臂: {exc}")
        print(errors[-1], file=sys.stderr, flush=True)
    if errors:
        raise RuntimeError("恢复未全部成功：" + "; ".join(errors))
    print("双臂恢复流程完成。未上使能、未下发运动目标。")


if __name__ == "__main__":
    if RUN_ROBOT:
        run()
    else:
        print("RUN_ROBOT=False，未连接实机。")

"""双臂直接运动到指定关节角（保留历史文件名，不再自动恢复关节超限）。
运行前退出其他控制程序正常结束下使能并断开，无异常/Ctrl+C 自动清理。
"""
from pathlib import Path
import math
import sys
import time

# -------------------- 直接修改这里 --------------------
RUN_ROBOT = False  # 迁移副本默认不连接实机；运行前修改为 True
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"
LEFT_TARGET_RAD = [1.35, 1.41, -1.71, 1.35, 1.52, 0.02, -0.03]  # 左臂 J1～J7，绝对关节角，弧度
RIGHT_TARGET_RAD = [-0.59, 0.96, 0.28, 1.02, -0.33, -0.25, -0.22]  # 右臂jointPos() 的 rad 可直接填入
LEFT_SPEED = RIGHT_SPEED = 0.1  # 关节速度比例，0.01=1%，0.1=10%，1.0=100%
STATE_TIMEOUT = 10.0  # 上下使能、模式切换的等待上限，秒
MOVE_TIMEOUT = 20.0  # 到位等待上限，秒不是指定运动时长
TARGET_TOL_DEG = 0.05  # 仅到位容差用度表示上面的运动目标均为 rad

SDK_ROOT = Path(__file__).resolve().parent / "sdk"
sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk


def check(ec):
    if ec.get("ec") != 0:
        raise RuntimeError(str(ec))


def wait_state(read, expected, ec):
    deadline = time.monotonic() + STATE_TIMEOUT
    actual = None
    while time.monotonic() < deadline:
        actual = read(ec)
        check(ec)
        if actual == expected:
            return
        time.sleep(0.05)
    raise TimeoutError(f"状态切换超时：期望 {expected}，实际 {actual}")


def run():
    # 顶部输入与 SDK 都是 rad，直接复制不要再调用 math.radians() 缩小目标。
    left_target = list(LEFT_TARGET_RAD)
    right_target = list(RIGHT_TARGET_RAD)
    if any(len(q) != 7 or not all(math.isfinite(v) for v in q) for q in (left_target, right_target)):
        raise ValueError("左右目标分别需要 7 个有限数值")
    if not (0 < LEFT_SPEED <= 1 and 0 < RIGHT_SPEED <= 1):
        raise ValueError("左右速度比例须在 (0, 1] 内")
    if not all(math.isfinite(v) and v > 0 for v in (STATE_TIMEOUT, MOVE_TIMEOUT, TARGET_TOL_DEG)):
        raise ValueError("等待时间和到位容差必须为正的有限数值")
    if LEFT_IP == RIGHT_IP or LOCAL_IP in (LEFT_IP, RIGHT_IP):
        raise ValueError("左右臂 IP 和本机 IP 不能重复")
    print(f"左臂 {LEFT_IP} 目标(rad)={left_target}对应度={[round(math.degrees(v), 2) for v in left_target]}", flush=True)
    print(f"右臂 {RIGHT_IP} 目标(rad)={right_target}对应度={[round(math.degrees(v), 2) for v in right_target]}", flush=True)

    # 1. SDK：创建左右独立句柄，并分别连接。
    left_robot = sdk.ArRobot()
    right_robot = sdk.ArRobot()
    left_ec, right_ec = {}, {}
    left_robot.connectToRobot(LEFT_IP, LOCAL_IP)
    right_robot.connectToRobot(RIGHT_IP, LOCAL_IP)

    # 2. SDK：先下使能，再切换普通运动命令模式、自动模式。
    left_robot.setPowerState(False, left_ec)
    right_robot.setPowerState(False, right_ec)

    wait_state(left_robot.powerState, sdk.PowerState.off, left_ec)
    wait_state(right_robot.powerState, sdk.PowerState.off, right_ec)

    left_robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, left_ec)
    right_robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, right_ec)

    wait_state(left_robot.operationState, sdk.OperationState.idle, left_ec)
    wait_state(right_robot.operationState, sdk.OperationState.idle, right_ec)

    left_robot.setOperateMode(sdk.OperateMode.automatic, left_ec)
    right_robot.setOperateMode(sdk.OperateMode.automatic, right_ec)

    # 3. SDK：清除伺服报警，再上使能清错不会修复实际关节超限。
    left_robot.clearServoAlarm(left_ec)
    right_robot.clearServoAlarm(right_ec)
    left_robot.setPowerState(True, left_ec)
    right_robot.setPowerState(True, right_ec)
    wait_state(left_robot.powerState, sdk.PowerState.on, left_ec)
    wait_state(right_robot.powerState, sdk.PowerState.on, right_ec)

    # 4. SDK：清空旧轨迹缓存，分别构造 MoveAbsJ 目标zone=0，终点停下。
    left_robot.moveReset(left_ec)
    right_robot.moveReset(right_ec)

    left_command = sdk.MoveAbsJCommand(left_target, 100., 0.)
    right_command = sdk.MoveAbsJCommand(right_target, 100., 0.)
    left_command.jointSpeed = LEFT_SPEED  # 设置后以关节速度比例为准
    right_command.jointSpeed = RIGHT_SPEED

    # 5. SDK：先把两个目标分别放入控制器缓存，再连续启动两臂。
    left_robot.moveAppend([left_command], sdk.PyString(), left_ec)
    right_robot.moveAppend([right_command], sdk.PyString(), right_ec)

    left_robot.moveStart(left_ec)
    right_robot.moveStart(right_ec)
    print("左右目标已启动两次调用存在时间差，不保证同一时刻起步或到达。", flush=True)

    # 6. SDK：读取实际位置和运行状态，等待两臂到位，避免下发后立即断开。
    deadline = time.monotonic() + MOVE_TIMEOUT
    while time.monotonic() < deadline:
        left_q = left_robot.jointPos(left_ec)
        right_q = right_robot.jointPos(right_ec)

        left_state = left_robot.operationState(left_ec)
        right_state = right_robot.operationState(right_ec)

        if (len(left_q) == len(right_q) == 7
                and all(math.isfinite(v) for v in (*left_q, *right_q))
                and max(abs(a - b) for a, b in zip(left_q, left_target)) <= math.radians(TARGET_TOL_DEG)
                and max(abs(a - b) for a, b in zip(right_q, right_target)) <= math.radians(TARGET_TOL_DEG)
                and left_state == right_state == sdk.OperationState.idle):
            break
        time.sleep(0.1)
    else:
        raise TimeoutError("双臂未在限定时间内到位本简版不自动停止，请现场处理")
    print(f"左臂到位反馈(rad)={list(left_q)}最大误差={max(abs(a - b) for a, b in zip(left_q, left_target)):.6f} rad")
    print(f"右臂到位反馈(rad)={list(right_q)}最大误差={max(abs(a - b) for a, b in zip(right_q, right_target)):.6f} rad")

    # 7. 仅正常完成时执行：SDK 下使能、确认、断开。无 try/finally 异常清理。
    left_robot.setPowerState(False, left_ec)
    right_robot.setPowerState(False, right_ec)
    wait_state(left_robot.powerState, sdk.PowerState.off, left_ec)
    wait_state(right_robot.powerState, sdk.PowerState.off, right_ec)
    left_robot.disconnectFromRobot(left_ec)
    right_robot.disconnectFromRobot(right_ec)
    print("两臂已到目标，并完成下使能、断开。")


if __name__ == "__main__":
    if RUN_ROBOT:
        run()
    else:
        print("RUN_ROBOT=False，未连接实机。")

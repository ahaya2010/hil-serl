"""AR 双臂自由拖动。运行即切换实机模式；Ctrl+C 关闭拖动、下使能、断开。
先退出 SpaceMouse、轨迹程序和其他控制会话。左右控制指令直接写在 run() 中。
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
FREE_DRAG = False  # False：按住各臂末端拖动键；True：免按键直接拖动
STATE_TIMEOUT = 5.0  # 状态切换超时，秒
POLL_SECONDS = 0.1  # 状态查询间隔，不是运动控制周期
STILL_SPEED = 0.01  # 下使能后允许的关节反馈噪声，rad/s
STILL_SECONDS = 0.3  # 复位模式前，连续静止确认时间

SDK_ROOT = Path(__file__).resolve().parent / "sdk"
sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk


def check(ec, label):
    if ec.get("ec") != 0:
        raise RuntimeError(f"{label}: {ec}")


def wait_state(read_state, allowed, ec, label):
    deadline = time.monotonic() + STATE_TIMEOUT
    actual = None
    while time.monotonic() < deadline:
        actual = read_state(ec)
        check(ec, label)
        if actual in allowed:
            return actual
        time.sleep(POLL_SECONDS)
    raise TimeoutError(f"{label} 超时：允许 {allowed}，实际 {actual}；请检查其他控制会话/控制器报警")


def wait_off_still(robot, ec, label):
    """只有下使能且持续静止，才允许清理残留 RT 模式。"""
    deadline, stable = time.monotonic() + STATE_TIMEOUT, None
    power, dq = None, []
    while time.monotonic() < deadline:
        power = robot.powerState(ec)  # SDK：实际上下电状态
        check(ec, label + " powerState")
        dq = robot.jointVel(ec)  # SDK：七轴实际速度，rad/s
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


def run():
    if LEFT_IP == RIGHT_IP or LOCAL_IP in (LEFT_IP, RIGHT_IP):
        raise ValueError("左右臂 IP 与本机 IP 必须互不相同")
    if not all(math.isfinite(v) and v > 0 for v in
               (STATE_TIMEOUT, POLL_SECONDS, STILL_SPEED, STILL_SECONDS)):
        raise ValueError("时间和静止阈值必须为正的有限数值")
    left_robot = sdk.ArRobot()  # SDK：左臂独立句柄
    right_robot = sdk.ArRobot()  # SDK：右臂独立句柄
    left_ec, right_ec = {}, {}
    left_connected = right_connected = False
    left_drag = right_drag = False
    failed = False
    print("启动将切换双臂至拖动模式；请先退出 SpaceMouse、轨迹及其他控制程序。")
    try:
        # 1. 分别连接；连接本身不下发目标关节角。
        left_robot.connectToRobot(LEFT_IP, LOCAL_IP)
        left_connected = True
        right_robot.connectToRobot(RIGHT_IP, LOCAL_IP)
        right_connected = True
        left_state = left_robot.operationState(left_ec); check(left_ec, "左臂 operationState")
        right_state = right_robot.operationState(right_ec); check(right_ec, "右臂 operationState")
        print(f"连接后：左 {LEFT_IP} {left_state}；右 {RIGHT_IP} {right_state}")

        # 2. 先下使能；清除报警不能替代停止和静止确认。
        left_robot.setPowerState(False, left_ec); check(left_ec, "左臂下使能")
        right_robot.setPowerState(False, right_ec); check(right_ec, "右臂下使能")
        wait_off_still(left_robot, left_ec, "左臂")
        wait_off_still(right_robot, right_ec, "右臂")

        # 3. Idle 退出旧 RT 模式；moveReset() 只清运动缓存，不能替代此步骤。
        left_robot.setMotionControlMode(sdk.MotionControlMode.Idle, left_ec); check(left_ec, "左臂退出旧模式")
        right_robot.setMotionControlMode(sdk.MotionControlMode.Idle, right_ec); check(right_ec, "右臂退出旧模式")
        wait_state(left_robot.operationState, (sdk.OperationState.idle,), left_ec, "左臂退出旧模式")
        wait_state(right_robot.operationState, (sdk.OperationState.idle,), right_ec, "右臂退出旧模式")

        # 4. 使用普通 SDK 命令模式和手动模式；不启动 RT 回调、不发送 ServoJ。
        left_robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, left_ec); check(left_ec, "左臂普通命令模式")
        right_robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, right_ec); check(right_ec, "右臂普通命令模式")
        left_robot.setOperateMode(sdk.OperateMode.manual, left_ec); check(left_ec, "左臂手动模式")
        right_robot.setOperateMode(sdk.OperateMode.manual, right_ec); check(right_ec, "右臂手动模式")
        wait_state(left_robot.operateMode, (sdk.OperateMode.manual,), left_ec, "左臂手动模式")
        wait_state(right_robot.operateMode, (sdk.OperateMode.manual,), right_ec, "右臂手动模式")
        left_robot.clearServoAlarm(left_ec); check(left_ec, "左臂清除伺服报警")
        right_robot.clearServoAlarm(right_ec); check(right_ec, "右臂清除伺服报警")
        wait_off_still(left_robot, left_ec, "左臂拖动前")
        wait_off_still(right_robot, right_ec, "右臂拖动前")
        wait_state(left_robot.operationState, (sdk.OperationState.idle,), left_ec, "左臂拖动前")
        wait_state(right_robot.operationState, (sdk.OperationState.idle,), right_ec, "右臂拖动前")

        # 5. SDK：0=轴空间，2=自由拖动。开启前必须手动、下使能；不要先 setPowerState(True)。
        # 先登记请求，避免指令已被控制器接收但返回异常时漏掉退出清理。
        left_drag = True
        left_robot.enableDrag(0, 2, left_ec, FREE_DRAG); check(left_ec, "左臂开启拖动")
        right_drag = True
        right_robot.enableDrag(0, 2, right_ec, FREE_DRAG); check(right_ec, "右臂开启拖动")

        # 仅在本程序 enableDrag 成功后兼容 RT 拖动状态；绝不把连接时的 rtControlling 当成成功。
        allowed = (sdk.OperationState.drag, sdk.OperationState.rtControlling)
        left_state = wait_state(left_robot.operationState, allowed, left_ec, "左臂开启拖动后")
        right_state = wait_state(right_robot.operationState, allowed, right_ec, "右臂开启拖动后")
        print(f"双臂拖动指令已接受：左 {left_state}；右 {right_state}")
        print("免按键直接拖动。" if FREE_DRAG else "请按住各臂末端拖动键进行拖动。")
        print("左右臂可同时独立拖动；Ctrl+C 关闭拖动、下使能并断开。")
        while True:
            time.sleep(POLL_SECONDS)
            left_state = left_robot.operationState(left_ec); check(left_ec, "左臂运行状态")
            right_state = right_robot.operationState(right_ec); check(right_ec, "右臂运行状态")
            left_mode = left_robot.operateMode(left_ec); check(left_ec, "左臂操作模式")
            right_mode = right_robot.operateMode(right_ec); check(right_ec, "右臂操作模式")
            left_power = left_robot.powerState(left_ec); check(left_ec, "左臂电源状态")
            right_power = right_robot.powerState(right_ec); check(right_ec, "右臂电源状态")
            if (left_state not in allowed or right_state not in allowed
                    or left_mode != sdk.OperateMode.manual or right_mode != sdk.OperateMode.manual
                    or left_power not in (sdk.PowerState.off, sdk.PowerState.on)
                    or right_power not in (sdk.PowerState.off, sdk.PowerState.on)):
                raise RuntimeError(f"拖动状态改变：左={left_state}/{left_mode}/{left_power}；"
                                   f"右={right_state}/{right_mode}/{right_power}")
    except KeyboardInterrupt:
        print("\n退出拖动……")
    except Exception:
        failed = True
        raise
    finally:
        # 6. 两臂先分别关闭拖动、请求下使能，再等待确认；一臂失败不阻断另一臂清理。
        errors = []
        for label, robot, ec, connected, requested in (
                ("左臂", left_robot, left_ec, left_connected, left_drag),
                ("右臂", right_robot, right_ec, right_connected, right_drag)):
            if not connected:
                continue
            if requested:
                try:
                    robot.disableDrag(ec); check(ec, label + "关闭拖动")  # SDK：关闭本次拖动
                except Exception as exc:
                    errors.append(f"{label} disableDrag: {exc}")
            try:
                robot.setPowerState(False, ec); check(ec, label + "下使能")  # SDK：断伺服使能
            except Exception as exc:
                errors.append(f"{label} setPowerState: {exc}")
        for label, robot, ec, connected in (
                ("左臂", left_robot, left_ec, left_connected),
                ("右臂", right_robot, right_ec, right_connected)):
            if not connected:
                continue
            try:
                wait_off_still(robot, ec, label)
                robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec); check(ec, label + "退出模式")
                wait_state(robot.operationState, (sdk.OperationState.idle,), ec, label + "退出模式")
                print(f"{label} 已确认下使能、静止、idle。")
            except Exception as exc:
                errors.append(f"{label} 状态确认/退出模式: {exc}")
            try:
                robot.disconnectFromRobot(ec); check(ec, label + "断开")  # SDK：释放该臂连接
            except Exception as exc:
                errors.append(f"{label} disconnectFromRobot: {exc}")
        if errors:
            print("清理未全部完成，请现场确认双臂状态：\n" + "\n".join(errors), file=sys.stderr)
            if not failed:
                raise RuntimeError("双臂退出清理存在失败，见上方详情")


if __name__ == "__main__":
    if RUN_ROBOT:
        run()
    else:
        print("RUN_ROBOT=False，未连接实机。")

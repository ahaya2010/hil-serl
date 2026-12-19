"""双臂 RL → ServoL：模型进程产生目标；控制进程定周期发送并回传真实状态。
需要控制器支持 4.0 ServoL；SDK 接口沿用 setServoJoint + CartesianPosition。
默认不连接实机。使用方法见 SDK与RL使用说明.md；所有参数在下方修改。
"""
from datetime import timedelta
from pathlib import Path
from queue import Empty, Full
import math
import multiprocessing as mp
import signal
import sys
import time
import numpy as np

# -------------------- 直接修改这里 --------------------
RUN_ROBOT = False
LEFT_IP, RIGHT_IP = "ROKAE_HOST_UNSET", "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"
MODEL_HZ = 20.0  # RL 的期望输出频率，允许短时波动
SEND_HZ = 20.0  # 独立控制进程的目标发送频率
LOOKAHEAD = 0.10  # s，Servo 前瞻参数；不是网络缓存或超时容忍时间
SERVO_KP = 0.0  # 沿用本地 ServoL 示例的初始增益
FILTER_HZ = 10.0  # 控制器滤波截止频率，不是通信频率
SMOOTH_SECONDS = 0.15  # 上位机一阶平滑时间常数，越大越柔和、滞后越大
MAX_LINEAR_SPEED = 0.05  # m/s，限制每帧目标平移增量
MAX_ANGULAR_SPEED = math.radians(20)  # rad/s，限制每帧目标旋转增量
MAX_TRANSLATION = 0.10  # m，目标相对本次起点的最大距离
MAX_ROTATION = math.radians(45)  # rad，目标相对本次起点的最大旋转
ACTION_TIMEOUT = 0.30  # 无新 action 超过此时间：停止双臂，不无限跟随旧目标
STATE_TIMEOUT = 0.20  # 无新反馈超过此时间：停止双臂
MAX_SEND_LATE = 0.010  # s，发送前/后相对截止时刻的最大迟到；不补帧追赶
RUN_SECONDS = 10.0  # 示例运行时长；默认 policy 保持启动时 TCP
MODEL_JITTER_SECONDS = 0.0  # 可设 0.01 模拟模型输出周期波动；不改变发送进程周期

SDK_ROOT = Path(__file__).resolve().parent / "sdk"
sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk

FIELDS = {"q": (sdk.RtSupportedFields.jointPos_m, 7),
          "dq": (sdk.RtSupportedFields.jointVel_m, 7),
          "tau": (sdk.RtSupportedFields.tau_m, 7),
          "tcp_matrix": (sdk.RtSupportedFields.tcpPose_m, 16)}


def check(ec):
    if ec.get("ec") != 0:
        raise RuntimeError(str(ec))


def wait_power(robot, expected, ec):
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        power = robot.powerState(ec);
        check(ec)
        if power == expected:
            return
        time.sleep(.05)
    raise TimeoutError(f"使能切换超时：{power}")


def put_latest(channel, value):
    """容量为 1 的非阻塞信箱；不让模型或接收端阻塞发送。满时丢弃旧帧。"""
    try:
        channel.put_nowait(value)
    except Full:
        try:
            channel.get_nowait()
            channel.put_nowait(value)
        except (Empty, Full):
            pass  # multiprocessing feeder 暂未就绪；下一次再发布，不等待


def pose(value):
    """绝对 TCP [x,y,z,w,qx,qy,qz]，米、单位四元数，各自机器人基坐标。"""
    p = np.array(value, dtype=float, copy=True)
    if p.shape != (7,) or not np.isfinite(p).all():
        raise ValueError("TCP 目标必须是 7 个有限数值，且四元数非零")
    norm = float(np.linalg.norm(p[3:]))
    if not math.isfinite(norm) or norm < 1e-8:
        raise ValueError("四元数范数无效")
    p[3:] /= norm
    return p


def matrix(p):
    w, x, y, z = p[3:]
    return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), p[0],
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), p[1],
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), p[2], 0., 0., 0., 1.]


def rotation_distance(a, b):
    return 2 * math.acos(float(np.clip(abs(a[3:] @ b[3:]), 0., 1.)))


def smooth(current, target, dt):
    """平移一阶平滑＋限速；姿态沿最短四元数弧平滑＋限速，无欧拉角跳变。"""
    result, goal = current.copy(), target.copy()
    alpha = -math.expm1(-dt / SMOOTH_SECONDS)
    delta = goal[:3] - current[:3]
    result[:3] += delta * min(alpha, MAX_LINEAR_SPEED * dt / max(np.linalg.norm(delta), 1e-12))
    if current[3:] @ goal[3:] < 0:
        goal[3:] *= -1  # q 与 -q 表示同一姿态，避免绕远路
    theta = math.acos(float(np.clip(current[3:] @ goal[3:], 0., 1.)))
    fraction = min(alpha, MAX_ANGULAR_SPEED * dt / max(2 * theta, 1e-12))
    if theta > 1e-6:
        result[3:] = (math.sin((1 - fraction) * theta) * current[3:] + math.sin(fraction * theta) * goal[3:]) / math.sin(theta)
    else:
        result[3:] = (1 - fraction) * current[3:] + fraction * goal[3:]
    result[3:] /= np.linalg.norm(result[3:])
    return result


def require_idle(robot, ec):
    """两臂都检查通过以后才开始配置，避免失败清理接管其他运动会话。"""
    state = robot.operationState(ec);
    check(ec)  # SDK：当前运行状态
    dq = robot.jointVel(ec);
    check(ec)  # SDK：当前关节速度，rad/s
    if state != sdk.OperationState.idle or len(dq) != 7 or not np.isfinite(dq).all() or max(abs(v) for v in dq) > .01:
        raise RuntimeError(f"请先停止其他程序并用 dual_arm_recover_sdk.py 恢复 idle：{state}")


def configure(robot, ec):
    """复用左右臂相同的 SDK 准备指令；不自动移动到预设起点。"""
    robot.clearServoAlarm(ec);
    check(ec)  # SDK：上使能前清伺服报警
    robot.setOperateMode(sdk.OperateMode.automatic, ec);
    check(ec)
    robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, ec);
    check(ec)
    rt = robot.getRtMotionController()  # SDK：获取本臂实时控制器
    rt.automaticErrorRecovery(ec);
    check(ec)  # SDK：恢复可恢复的实时错误
    rt.setFilterFrequency(FILTER_HZ, FILTER_HZ, FILTER_HZ, ec);
    check(ec)
    rt.setServoJoint(1 / SEND_HZ, LOOKAHEAD, SERVO_KP, ec);
    check(ec)  # SDK：开启低频 Servo；必须在 startMove 前
    tool = robot.toolset(ec);
    check(ec)
    tcp = np.array(sdk.utility.postureToTransArray(list(tool.end.trans) + list(tool.end.rpy))).reshape(4, 4)
    rt.setEndEffectorFrame(tcp.ravel().tolist(), ec);
    check(ec)  # SDK：沿用当前工具 TCP
    robot.setPowerState(True, ec);
    check(ec)  # SDK：上使能
    wait_power(robot, sdk.PowerState.on, ec)
    reference = robot.cartPosture(sdk.CoordinateType.flangeInBase, ec);
    check(ec)
    flange = np.array(sdk.utility.postureToTransArray(list(reference.trans) + list(reference.rpy))).reshape(4, 4)
    initial = flange @ tcp  # 当前 TCP 在基坐标中的位姿；不是 reference.pos
    rpy = sdk.utility.transArrayToPosture(initial.ravel().tolist())[3:]
    home = pose([*initial[:3, 3], *sdk.utility.eulerToQuaternion(rpy)])
    cmd = sdk.CartesianPosition()  # SDK：传输对象用 16 元素矩阵，不直接传四元数
    cmd.pos = matrix(home)
    cmd.elbow, cmd.hasElbow = reference.elbow, reference.hasElbow
    cmd.confData, cmd.external = list(reference.confData), list(reference.external)
    return rt, home, cmd


def feedback(robot, previous=None, limit=8):
    """SDK 反馈队列有缓存：有限次排空后再读取同一帧的各字段，禁止把旧帧标成新帧。"""
    count = 0
    while robot.updateRobotState(timedelta(0)):
        count += 1
        if count > limit:
            raise RuntimeError("实时反馈积压；停止，不把旧缓存当成当前状态")
    if not count:
        return previous
    result = {"received_at": time.monotonic(), "sample": 1 if previous is None else previous["sample"] + 1}
    for name, (field, size) in FIELDS.items():
        value = sdk.PyTypeVectorDouble()
        if robot.getStateData(field, value, size) != 0:  # SDK：读取刚更新帧中的字段
            raise RuntimeError(f"反馈字段不可用：{field}")
        result[name] = list(value.get())
        if len(result[name]) != size or not np.isfinite(result[name]).all():
            raise RuntimeError(f"反馈无效：{field}")
    tcp = np.array(result["tcp_matrix"]).reshape(4, 4)
    if (not np.allclose(tcp[3], [0., 0., 0., 1.], atol=1e-6)
            or not np.allclose(tcp[:3, :3].T @ tcp[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(tcp[:3, :3]), 1., atol=1e-5)):
        raise RuntimeError("反馈 TCP 不是合法齐次矩阵")
    rpy = sdk.utility.transArrayToPosture(result["tcp_matrix"])[3:]
    result["tcp_pose"] = pose([*tcp[:3, 3], *sdk.utility.eulerToQuaternion(rpy)]).tolist()
    return result


def accept_action(action, previous_seq, initial, now):
    if not math.isfinite(action["created_at"]) or not 0 <= now - action["created_at"] <= ACTION_TIMEOUT:
        raise RuntimeError("action 已过期或时间戳无效")
    if not isinstance(action["seq"], int) or action["seq"] <= previous_seq:
        raise RuntimeError("action 序号必须递增")
    left, right = pose(action["left"]), pose(action["right"])
    for target, home in ((left, initial["left"]), (right, initial["right"])):
        if np.linalg.norm(target[:3] - home[:3]) > MAX_TRANSLATION or rotation_distance(target, home) > MAX_ROTATION:
            raise RuntimeError("action 超出本次起点的目标范围；这不是环境防碰撞检查")
    return left, right


def control_process(actions, states, errors, stop):
    """只有此进程拥有机器人句柄。每帧分别调用左右 SDK，推理不在此进程执行。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C 交给主进程，再通过 stop 统一退出
    left_robot, right_robot = sdk.ArRobot(), sdk.ArRobot()
    left_ec, right_ec = {}, {}
    left_rt = right_rt = None
    left_connected = right_connected = False
    owned = left_receiving = right_receiving = False
    failure, cleanup_errors = None, []
    try:
        left_robot.connectToRobot(LEFT_IP, LOCAL_IP);
        left_connected = True
        right_robot.connectToRobot(RIGHT_IP, LOCAL_IP);
        right_connected = True
        require_idle(left_robot, left_ec)
        require_idle(right_robot, right_ec)
        owned = True
        left_rt, left_home, left_cmd = configure(left_robot, left_ec)
        right_rt, right_home, right_cmd = configure(right_robot, right_ec)
        initial = {"left": left_home, "right": right_home}
        fields = [field for field, _ in FIELDS.values()]
        left_receiving = True
        left_robot.startReceiveRobotState(timedelta(milliseconds=8), fields)  # SDK：125 Hz 状态流
        right_receiving = True
        right_robot.startReceiveRobotState(timedelta(milliseconds=8), fields)
        left_state, right_state = feedback(left_robot, limit=512), feedback(right_robot, limit=512)
        # 启动前允许清空初始化期间的缓存；开始运动后只允许少量待取帧。
        deadline, ready_deadline = time.monotonic(), time.monotonic() + 10
        action, seq, started = None, -1, False
        left_target, right_target = left_home.copy(), right_home.copy()
        timing = {"sent_seq": -1, "left_sent_at": None, "right_sent_at": None, "late_ms": 0., "pair_ms": 0.}
        publish_at = 0.
        while not stop.is_set():
            now = time.monotonic()
            if now >= deadline and started:
                if now - deadline > MAX_SEND_LATE:
                    raise RuntimeError(f"发送前迟到 {(now - deadline) * 1000:.1f} ms；不追帧补发")
                try:
                    new = actions.get_nowait()  # 非阻塞读取最新双臂配对目标
                    left_goal, right_goal = accept_action(new, seq, initial, time.monotonic())
                    action, seq = new, new["seq"]
                except Empty:
                    pass
                if now - action["created_at"] > ACTION_TIMEOUT:
                    raise RuntimeError("RL action 中断超时")
                if any(now - s["received_at"] > STATE_TIMEOUT for s in (left_state, right_state)):
                    raise RuntimeError("机器人状态接收超时")
                if left_rt.hasMotionError() or right_rt.hasMotionError():
                    raise RuntimeError("控制器报告实时运动错误")
                # 每一发送周期只向新目标走一步；不直接跳到抖动的模型目标。
                left_target = smooth(left_target, left_goal, 1 / SEND_HZ)
                right_target = smooth(right_target, right_goal, 1 / SEND_HZ)
                left_cmd.pos, right_cmd.pos = matrix(left_target), matrix(right_target)
                sent_left = time.monotonic()
                if sent_left - deadline > MAX_SEND_LATE:
                    raise RuntimeError("目标处理耗时超限；不发送迟到目标")
                left_rt.sendCommand(left_cmd)  # SDK：左臂 ServoL；控制器插补、滤波
                if time.monotonic() - deadline > MAX_SEND_LATE:
                    raise RuntimeError(f"左臂 SDK 发送超时，action={seq}，迟到 {(time.monotonic() - deadline) * 1000:.1f} ms；不补发右臂")
                sent_right = time.monotonic()
                right_rt.sendCommand(right_cmd)  # SDK：同一帧右臂目标；不承诺硬件同步
                late = time.monotonic() - deadline
                if late > MAX_SEND_LATE:
                    raise RuntimeError(f"右臂 SDK 发送后迟到 {late * 1000:.1f} ms")
                timing = {"sent_seq": seq, "left_sent_at": sent_left, "right_sent_at": sent_right,
                          "left_period_ms": (sent_left - timing["left_sent_at"]) * 1000,
                          "right_period_ms": (sent_right - timing["right_sent_at"]) * 1000,
                          "late_ms": late * 1000, "pair_ms": (sent_right - sent_left) * 1000}
                deadline = sent_left + 1 / SEND_HZ  # 从实际发送时刻排下一帧，禁止缩短间隔追赶

            left_state = feedback(left_robot, left_state)
            right_state = feedback(right_robot, right_state)
            now = time.monotonic()
            if left_state is not None and right_state is not None:
                if any(now - s["received_at"] > STATE_TIMEOUT for s in (left_state, right_state)):
                    raise RuntimeError("机器人状态中断")
                if now >= publish_at:
                    put_latest(states, {"left": left_state, "right": right_state,
                                        "initial": initial, "timing": timing,
                                        "command": {"left": left_target.copy(), "right": right_target.copy()}})
                    publish_at = now + .02  # 最多 50 Hz 回传 RL；不是重复伪造采样时间
                if not started:
                    try:
                        action = actions.get_nowait()
                        left_goal, right_goal = accept_action(action, seq, initial, time.monotonic())
                        seq = action["seq"]
                        left_rt.startMove(sdk.RtControllerMode.cartesianPosition)  # SDK：启用笛卡尔伺服
                        right_rt.startMove(sdk.RtControllerMode.cartesianPosition)
                        deadline = time.monotonic()
                        left_rt.sendCommand(left_cmd)  # 首帧保持实际起点，尚不使用模型目标
                        first_right = time.monotonic()
                        if first_right - deadline > MAX_SEND_LATE:
                            raise RuntimeError("ServoL 左臂首帧发送超时")
                        right_rt.sendCommand(right_cmd)
                        if time.monotonic() - deadline > MAX_SEND_LATE:
                            raise RuntimeError("ServoL 首帧发送超时")
                        timing.update(left_sent_at=deadline, right_sent_at=first_right)
                        started, deadline = True, deadline + 1 / SEND_HZ
                    except Empty:
                        pass
            if not started and now > ready_deadline:
                raise TimeoutError("等待首帧 state/action 超时")
            time.sleep(max(0., min(.002, deadline - time.monotonic())) if started else .002)
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
    finally:
        stop.set()
        # 先分别停止两臂，再分别下使能/断开；单侧失败不跳过另一侧。
        for rt in (left_rt, right_rt):
            if rt is not None:
                for operation in (rt.stopMove, rt.stopServoJoint):  # SDK：结束伺服；此路线没有 startLoop/stopLoop
                    try:
                        operation()
                    except Exception as exc:
                        cleanup_errors.append(str(exc))
        for robot, ec, connected, receiving in ((left_robot, left_ec, left_connected, left_receiving),
                                                (right_robot, right_ec, right_connected, right_receiving)):
            if connected:
                if owned:
                    try:
                        robot.setPowerState(False, ec);
                        check(ec)  # SDK：下使能
                        wait_power(robot, sdk.PowerState.off, ec)
                        robot.setMotionControlMode(sdk.MotionControlMode.Idle, ec);
                        check(ec)
                    except Exception as exc:
                        cleanup_errors.append(str(exc))
                if receiving:
                    try:
                        robot.stopReceiveRobotState()
                    except Exception as exc:
                        cleanup_errors.append(str(exc))
                try:
                    robot.disconnectFromRobot(ec);
                    check(ec)  # SDK：断开连接
                except Exception as exc:
                    cleanup_errors.append(str(exc))
        if failure or cleanup_errors:
            errors.put({"failure": failure, "cleanup": cleanup_errors})


def policy(state, elapsed):
    """替换这里接 RL。左右独立定义；返回各自基坐标中的绝对 TCP xyz+wxyz。"""
    left_action = state["initial"]["left"].copy()
    right_action = state["initial"]["right"].copy()
    # 实际模型示例：left_action, right_action = model(state['left'], state['right'])
    # 已有 (N, 7) 序列：k = min(int(elapsed * MODEL_HZ), len(left_sequence)-1)
    # left_action, right_action = left_sequence[k], right_sequence[k]
    return left_action, right_action  # 默认保持初始 TCP，不生成测试运动


def run():
    if not RUN_ROBOT:
        print("RUN_ROBOT=False：未连接机器人。确认参数后改为 True；默认 policy 保持初始 TCP。")
        return
    if len({LEFT_IP, RIGHT_IP, LOCAL_IP}) != 3:
        raise ValueError("左右机器人和本机 IP 必须不同")
    values = (MODEL_HZ, SEND_HZ, LOOKAHEAD, FILTER_HZ, SMOOTH_SECONDS, MAX_LINEAR_SPEED,
              MAX_ANGULAR_SPEED, ACTION_TIMEOUT, STATE_TIMEOUT, MAX_SEND_LATE, RUN_SECONDS)
    if (not all(math.isfinite(v) and v > 0 for v in (*values, MAX_TRANSLATION, MAX_ROTATION))
            or not .001 < 1 / SEND_HZ <= .1 or MAX_SEND_LATE >= 1 / SEND_HZ
            or not .001 < LOOKAHEAD <= .3 or not 1 <= FILTER_HZ <= 1000
            or not math.isfinite(SERVO_KP) or SERVO_KP < 0 or MAX_ROTATION > math.pi
            or not 0 <= MODEL_JITTER_SECONDS < 1 / MODEL_HZ):
        raise ValueError("周期、频率、限速和超时参数无效")
    ctx = mp.get_context("spawn")  # 不 fork 已连接的 SDK/模型线程
    actions, states, errors, stop = ctx.Queue(1), ctx.Queue(1), ctx.Queue(), ctx.Event()
    worker = ctx.Process(target=control_process, args=(actions, states, errors, stop))
    worker.start()
    try:
        state, started, seq = None, None, 0
        boot_deadline = time.monotonic() + 60
        while worker.is_alive() and not stop.is_set():
            model_tick = time.monotonic()
            try:
                state = states.get(timeout=.05)
            except Empty:
                if state is None:
                    if time.monotonic() > boot_deadline:
                        raise TimeoutError("控制进程初始化超时")
                    continue
            now = time.monotonic()
            if any(now - state[side]["received_at"] > STATE_TIMEOUT for side in ("left", "right")):
                raise RuntimeError("模型收到的 state 已过期")
            started = now if started is None else started
            if now - started >= RUN_SECONDS:
                break
            left_action, right_action = policy(state, now - started)  # 只在本进程推理
            now = time.monotonic()
            if any(now - state[side]["received_at"] > STATE_TIMEOUT for side in ("left", "right")):
                raise RuntimeError("推理过慢：输出依赖的 state 已过期")
            put_latest(actions, {"seq": seq, "created_at": now, "left": left_action, "right": right_action})
            if seq % 20 == 0:
                print(f"action={seq}；控制进程上次发送统计：{state['timing']}", flush=True)
            seq += 1
            # 模型侧输出节拍；即使这里波动，控制进程仍有自己的定时器。
            stop.wait(max(0., model_tick + 1 / MODEL_HZ + MODEL_JITTER_SECONDS * math.sin(seq) - time.monotonic()))
    except KeyboardInterrupt:
        print("Ctrl+C：请求停止双臂、下使能并断开。", flush=True)
    finally:
        stop.set()
        worker.join()  # 不 terminate()，让控制进程执行 SDK 清理
        try:
            error = errors.get(timeout=.2)
        except Empty:
            if worker.exitcode != 0:
                raise RuntimeError(f"控制进程异常退出：{worker.exitcode}")
        else:
            raise RuntimeError(str(error))


if __name__ == "__main__":
    run()

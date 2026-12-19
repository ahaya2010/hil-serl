"""全人工 / RL 异常接管验证。复用 dual_arm_rl_servol 的唯一 SDK 发送进程。
默认：模拟机器人 + 模拟鼠标，绝不连接实机；使用方法见 使用示例与人工接管.md。
"""
from pathlib import Path
from queue import Empty
import json
import math
import multiprocessing as mp
import select
import signal
import sys
import time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dual_arm_rl_servol as core

# -------------------- 直接修改这里 --------------------
RUN_ROBOT = False
INPUT_SOURCE = "simulated"       # simulated：自动验证；spacemouse：真实鼠标，可配模拟机器人
CONTROL_MODE = "assist"          # manual：全人工；assist：RL + 异常时人工接管
START_ARM = "left"
LEFT_IP, RIGHT_IP, LOCAL_IP = "ROKAE_HOST_UNSET", "ROKAE_HOST_UNSET", "ROKAE_HOST_UNSET"
MODEL_HZ, ACTION_HZ, SEND_HZ = 20., 20., 20.
RUN_SECONDS = 7.0                # 实际遥操作可增大；到时也会正常停止
MODEL_TIMEOUT = .30             # 模型无有效输出超过此时间，转人工保持
MOUSE_TIMEOUT = .25              # 非零鼠标轴数据无更新则保持，必须回中重新激活
CENTER_SECONDS = .15            # 接管/切臂后先回中；不需要一直按住按钮
MOUSE_PATH = None
ARM_BUTTON = 0                  # 按一下切换左/右臂；编号从 0 开始
MODE_BUTTON = 1                 # assist 模式：按一下接管，再按一下申请恢复 RL
DEADZONE = .08
MOUSE_LINEAR_SPEED = .02         # m/s，鼠标满量程的平移速度
MOUSE_ANGULAR_SPEED = math.radians(10)  # rad/s
# 当前安装对应：鼠标采用 ROS 方向，世界 X前/Y左/Z上，再转各自机器人基坐标。
LEFT_BASE_RPY_DEG = (-90., 0., 0.)
RIGHT_BASE_RPY_DEG = (90., 0., 0.)
LINEAR_DIRECTION = (1., 1., 1.)
ANGULAR_DIRECTION = (1., 1., 1.)
MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED = .05, math.radians(20)  # ServoL 每帧目标限速
SMOOTH_SECONDS, FILTER_HZ, LOOKAHEAD = .15, 10., .10
RESUME_MAX_DISTANCE = .01        # 新 RL 计划首点距接管保持点不得超过 1 cm
RESUME_MAX_ANGLE = math.radians(5)

ROOT = Path(__file__).resolve().parent


def quat_multiply(a, b):
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w*W-x*X-y*Y-z*Z, w*X+x*W+y*Z-z*Y,
                     w*Y-x*Z+y*W+z*X, w*Z+x*Y-y*X+z*W])


def mouse_target(current, axes, dt, arm):
    """鼠标六轴→世界速度→本臂基坐标速度→绝对 TCP xyz+wxyz。"""
    u = np.clip(np.asarray(axes, dtype=float), -1., 1.)
    u = np.sign(u)*np.maximum(np.abs(u)-DEADZONE, 0.)/(1-DEADZONE)
    rpy = LEFT_BASE_RPY_DEG if arm == "left" else RIGHT_BASE_RPY_DEG
    R = np.array(core.sdk.utility.postureToTransArray([0., 0., 0., *np.radians(rpy)])).reshape(4, 4)[:3, :3].T
    goal = current.copy()
    goal[:3] += R @ (u[:3]*LINEAR_DIRECTION) * MOUSE_LINEAR_SPEED * dt
    rotation = R @ (u[3:]*ANGULAR_DIRECTION) * MOUSE_ANGULAR_SPEED * dt
    angle = np.linalg.norm(rotation)
    delta = np.r_[math.cos(angle/2), rotation*(math.sin(angle/2)/angle if angle > 1e-12 else .5)]
    goal[3:] = quat_multiply(delta, current[3:])  # 基坐标增量：左乘
    return core.pose(goal)


class Supervisor:
    """只决定 action 来源，不持有机器人句柄；SDK 始终由同一个进程发送。"""
    def __init__(self, state, now, mode=CONTROL_MODE):
        self.full_manual = mode == "manual"
        self.mode = "human" if self.full_manual else "wait_rl"
        self.arm, self.epoch, self.model_seq = START_ARM, 0, -1
        self.goals = self.hold_targets(state)
        self.anchor = {k: v.copy() for k, v in self.goals.items()}
        self.last_model, self.center_since, self.armed = now, None, False
        self.reason = "全人工启动" if self.full_manual else "等待初始 RL 计划"

    @staticmethod
    def hold_targets(state):
        # 使用最近已发送的平滑目标，避免从远处的旧 RL 终点开始人工积分。
        return {side: core.pose(state["command"][side]) for side in ("left", "right")}

    def takeover(self, state, reason):
        self.mode, self.epoch, self.model_seq = "human", self.epoch+1, -1
        self.goals = self.hold_targets(state)
        self.armed, self.center_since, self.reason = False, None, reason

    def event(self, event, state, now):
        if event in ("left", "right", "arm"):
            self.arm = ("right" if self.arm == "left" else "left") if event == "arm" else event
            if self.mode == "human":
                self.takeover(state, "切臂后回中，另一臂保持")
        elif event in ("manual", "anomaly"):
            self.takeover(state, "人工接管" if event == "manual" else "模拟任务偏离")
        elif event == "mode":
            self.event("resume" if self.mode == "human" else "manual", state, now)
        elif event == "resume" and not self.full_manual and self.mode == "human":
            if self.center_since is None or now-self.center_since < CENTER_SECONDS:
                self.reason = "恢复 RL 前请先回中，再按恢复键"
                return
            self.goals = self.hold_targets(state)
            self.anchor = {k: v.copy() for k, v in self.goals.items()}
            self.epoch, self.model_seq = self.epoch+1, -1  # 旧推理/旧 chunk 均失效
            self.mode, self.last_model, self.reason = "wait_rl", now, "从当前状态重新规划"

    def model_result(self, result, state, now):
        if self.mode == "human" or result["epoch"] != self.epoch or result["seq"] <= self.model_seq:
            return  # 丢弃接管前的在途结果，不允许它夺回控制权
        try:
            if result.get("problem"):
                raise ValueError(result["problem"])
            if now-result["observed_at"] > core.STATE_TIMEOUT:
                raise ValueError("推理使用的 state 已过期")
            left, right = core.accept_action(result, self.model_seq, state["initial"], now)
            goals = {"left": left, "right": right}
            if self.mode == "wait_rl":
                for side in ("left", "right"):
                    if (np.linalg.norm(goals[side][:3]-self.anchor[side][:3]) > RESUME_MAX_DISTANCE
                            or core.rotation_distance(goals[side], self.anchor[side]) > RESUME_MAX_ANGLE):
                        raise ValueError("新计划首点离当前保持点过远，请重新规划")
            self.goals, self.model_seq, self.last_model = goals, result["seq"], now
            self.mode, self.reason = "rl", "有效 RL 目标"
        except (ValueError, RuntimeError, KeyError, TypeError) as exc:
            self.takeover(state, f"模型异常：{exc}")

    def step(self, state, axes, updated_at, now, dt):
        axes = np.asarray(axes, dtype=float)
        if axes.shape != (6,) or not np.isfinite(axes).all():
            raise ValueError("鼠标六轴输入无效")
        centered = np.max(np.abs(axes)) <= DEADZONE
        if centered:
            self.center_since = now if self.center_since is None else self.center_since
        else:
            self.center_since = None
        if self.mode != "human" and now-self.last_model > MODEL_TIMEOUT:
            self.takeover(state, "模型输出超时，转人工保持")
        if self.mode == "human":
            if not centered and now-updated_at > MOUSE_TIMEOUT:
                self.armed, self.center_since, self.reason = False, None, "鼠标非零数据过期，请回中"
            if self.center_since is not None and now-self.center_since >= CENTER_SECONDS:
                self.armed = True
            if self.armed and not centered:
                candidate = mouse_target(self.goals[self.arm], axes, dt, self.arm)
                home = state["initial"][self.arm]
                if (np.linalg.norm(candidate[:3]-home[:3]) > core.MAX_TRANSLATION
                        or core.rotation_distance(candidate, home) > core.MAX_ROTATION):
                    self.armed, self.reason = False, "人工目标到达范围边界；保持并回中"
                else:
                    self.goals[self.arm] = candidate
        return {side: value.copy() for side, value in self.goals.items()}


def rl_policy(state, elapsed, anchor):
    """接实际模型只改此函数。每次 epoch 改变，policy_worker 会重新给定 anchor/elapsed。"""
    left, right = anchor["left"].copy(), anchor["right"].copy()
    # 实际模型示例：left, right = model(state['left'], state['right'])
    if not RUN_ROBOT:  # 离线示例运动；实机默认仍保持，直到你替换模型
        offset = .015*math.sin(elapsed)
        left[0] += offset
        right[0] -= offset
    return left, right


def task_anomaly(state, left_action, right_action):
    """接任务/置信度判断：有问题返回原因字符串，正常返回 None。不是硬件报警恢复。"""
    return None


def policy_worker(observations, results, stop, real=False):
    global RUN_ROBOT
    RUN_ROBOT = real  # spawn 后也沿用调用方模式，实机绝不使用离线正弦示例
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    epoch, epoch_started, anchor = None, None, None
    while not stop.is_set():
        try:
            request = observations.get(timeout=.05)
        except Empty:
            continue
        now = time.monotonic()
        if request["epoch"] != epoch:
            epoch, epoch_started, anchor = request["epoch"], now, request["anchor"]
            # 真实模型在此清除旧 action chunk / 时序缓存，按 request['state'] 重新规划。
        result = {"epoch": epoch, "seq": request["seq"], "observed_at": request["observed_at"]}
        try:
            if request.get("simulate_delay"):
                stop.wait(.6)  # 模拟推理卡顿；主进程仍能读取鼠标并接管
            left, right = rl_policy(request["state"], now-epoch_started, anchor)
            result.update(left=left, right=right, problem=task_anomaly(request["state"], left, right))
        except Exception as exc:
            result["problem"] = f"{type(exc).__name__}: {exc}"
        result["created_at"] = time.monotonic()
        core.put_latest(results, result)


def control_entry(actions, states, errors, stop, real):
    core.LEFT_IP, core.RIGHT_IP, core.LOCAL_IP = LEFT_IP, RIGHT_IP, LOCAL_IP
    core.SEND_HZ, core.LOOKAHEAD, core.FILTER_HZ = SEND_HZ, LOOKAHEAD, FILTER_HZ
    core.MAX_LINEAR_SPEED, core.MAX_ANGULAR_SPEED, core.SMOOTH_SECONDS = MAX_LINEAR_SPEED, MAX_ANGULAR_SPEED, SMOOTH_SECONDS
    if real:
        core.control_process(actions, states, errors, stop)  # 唯一创建左右 SDK 句柄的位置
    else:
        simulated_controller(actions, states, errors, stop)


def simulated_controller(actions, states, errors, stop):
    """仅验证数据流/仲裁；理想跟随平滑命令，不模拟机器人动力学或碰撞。"""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    initial = {"left": core.pose([.4, .2, .3, 1, 0, 0, 0]), "right": core.pose([.4, -.2, .3, 1, 0, 0, 0])}
    current, goals = {k: v.copy() for k, v in initial.items()}, initial
    seq, received, count = -1, None, 0
    try:
        while not stop.is_set():
            tick = time.monotonic()
            try:
                action = actions.get_nowait()
                left, right = core.accept_action(action, seq, initial, time.monotonic())
                goals, seq, received = {"left": left, "right": right}, action["seq"], action["created_at"]
            except Empty:
                pass
            if received is not None and tick-received > core.ACTION_TIMEOUT:
                raise RuntimeError("仲裁 action 中断；模拟控制器停止")
            state = {"initial": initial, "timing": {"sent_seq": seq}, "simulated": True}
            for side in ("left", "right"):
                current[side] = core.smooth(current[side], goals[side], 1/SEND_HZ)
                state[side] = {"tcp_pose": current[side].tolist(), "tcp_matrix": core.matrix(current[side]),
                               "q": [0.]*7, "dq": [0.]*7, "tau": [0.]*7, "received_at": tick, "sample": count}
            state["command"] = {k: v.copy() for k, v in current.items()}
            core.put_latest(states, state)
            count += 1
            stop.wait(max(0., tick+1/SEND_HZ-time.monotonic()))
    except BaseException as exc:
        errors.put({"failure": str(exc)})
        stop.set()


def scripted_input(elapsed, fired):
    """离线场景：任务异常→左臂人工→右臂人工→恢复 RL→推理超时→再次恢复。"""
    events = []
    for at, event in ((1., "anomaly"), (2.2, "right"), (3.3, "resume"), (5.6, "resume")):
        if elapsed >= at and at not in fired:
            fired.add(at)
            events.append(event)
    axes = np.zeros(6)
    if 1.5 <= elapsed < 2.0:
        axes[0] = .6
    elif 2.6 <= elapsed < 3.0:
        axes[1] = .6
    elif 4.9 <= elapsed < 5.3:
        axes[2] = .5
    return axes, events


def run():
    if CONTROL_MODE not in ("manual", "assist") or INPUT_SOURCE not in ("simulated", "spacemouse"):
        raise ValueError("检查 CONTROL_MODE / INPUT_SOURCE")
    if RUN_ROBOT and INPUT_SOURCE != "spacemouse":
        raise ValueError("自动模拟场景仅能离线运行；实机请设置 INPUT_SOURCE='spacemouse'")
    if START_ARM not in ("left", "right") or ARM_BUTTON == MODE_BUTTON:
        raise ValueError("检查 START_ARM 和按钮编号")
    if not all(math.isfinite(v) and v > 0 for v in (MODEL_HZ, ACTION_HZ, SEND_HZ, RUN_SECONDS, MODEL_TIMEOUT,
            MOUSE_TIMEOUT, CENTER_SECONDS, MOUSE_LINEAR_SPEED, MOUSE_ANGULAR_SPEED, MAX_LINEAR_SPEED,
            MAX_ANGULAR_SPEED, SMOOTH_SECONDS, RESUME_MAX_DISTANCE, RESUME_MAX_ANGLE)):
        raise ValueError("频率/速度/时长须为正有限值")
    if (not .001 < 1/SEND_HZ <= .1 or not .001 < LOOKAHEAD <= .3 or not 1 <= FILTER_HZ <= 1000
            or not 0 <= DEADZONE < 1 or not 1/ACTION_HZ < core.ACTION_TIMEOUT
            or core.MAX_SEND_LATE >= 1/SEND_HZ or len({LEFT_IP, RIGHT_IP, LOCAL_IP}) != 3):
        raise ValueError("Servo 周期、action 周期、滤波或 IP 配置不合法")
    ctx = mp.get_context("spawn")
    actions, states, errors, observations, results = [ctx.Queue(1) for _ in range(5)]
    stop, mouse, controller, model = ctx.Event(), None, None, None
    mouse_sample, mouse_events, previous_buttons = [np.zeros(6), -math.inf], [], []
    def axes_callback(s):
        mouse_sample[:] = [np.array([s.x, s.y, s.z, s.roll, s.pitch, s.yaw]), time.monotonic()]
    def button_callback(s, buttons):
        for index, event in ((ARM_BUTTON, "arm"), (MODE_BUTTON, "mode")):
            if index < len(buttons) and buttons[index] and (index >= len(previous_buttons) or not previous_buttons[index]):
                mouse_events.append(event)  # 按下沿触发，不是按住运动
        previous_buttons[:] = buttons
    log_directory = ROOT / "logs"
    log_directory.mkdir(exist_ok=True)
    log_path = log_directory / f"intervention_{CONTROL_MODE}_{time.time_ns()}.jsonl"
    print(f"机器人={'实机' if RUN_ROBOT else '模拟'}；输入={INPUT_SOURCE}；模式={CONTROL_MODE}", flush=True)
    try:
        if INPUT_SOURCE == "spacemouse":
            sys.path.insert(0, str(ROOT / "vendor"))
            import pyspacemouse
            options = dict(dof_callback=axes_callback, button_callback=button_callback, axis_convention=pyspacemouse.AxisConvention.ROS)
            mouse = pyspacemouse.open_by_path(MOUSE_PATH, **options) if MOUSE_PATH else pyspacemouse.open(**options)
            if mouse is None:
                raise RuntimeError("无法打开 SpaceMouse")
        controller = ctx.Process(target=control_entry, args=(actions, states, errors, stop, RUN_ROBOT))
        controller.start()
        if CONTROL_MODE == "assist":
            model = ctx.Process(target=policy_worker, args=(observations, results, stop, RUN_ROBOT))
            model.start()
        state, supervisor, start, previous_label = None, None, None, None
        seq, observation_seq, next_action, next_model, fired = 0, 0, 0., 0., set()
        boot_deadline = time.monotonic()+60
        print("鼠标按钮0切臂、按钮1接管/恢复；终端可输入 l/r 切臂、m 接管、a 恢复、q 退出（回车）。", flush=True)
        with log_path.open("w") as log:
            while not stop.is_set() and controller.is_alive():
                if model is not None and not model.is_alive():
                    # 模型崩溃允许转人工；控制进程崩溃则结束整个程序。
                    if supervisor is not None and supervisor.mode != "human":
                        supervisor.takeover(state, "模型进程退出，转人工保持")
                try:
                    state = states.get_nowait()
                except Empty:
                    pass
                now = time.monotonic()
                if state is None:
                    if now > boot_deadline:
                        raise TimeoutError("等待控制进程初始化超时")
                    stop.wait(.005)
                    continue
                if any(now-state[side]["received_at"] > core.STATE_TIMEOUT for side in ("left", "right")):
                    raise RuntimeError("机器人反馈过期；停止，不转鼠标继续运行")
                if supervisor is None:
                    supervisor, start = Supervisor(state, now, mode=CONTROL_MODE), now
                elapsed = now-start
                if elapsed >= RUN_SECONDS:
                    break
                events = []
                if mouse is not None:
                    mouse.read()  # 只有真实轴包刷新 updated_at
                    events, mouse_events[:] = mouse_events.copy(), []
                    axes, updated = mouse_sample
                else:
                    axes, events = scripted_input(elapsed, fired)
                    updated = now
                if not np.isfinite(axes).all():
                    raise ValueError("鼠标输入无效")
                if np.max(np.abs(axes)) > DEADZONE:
                    supervisor.center_since = None  # 恢复键也必须检查此刻输入，不能沿用上一帧的回中状态
                if sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                    key = sys.stdin.readline().strip().lower()
                    events.append({"l": "left", "r": "right", "m": "manual", "a": "resume", "q": "quit"}.get(key, ""))
                if "quit" in events:
                    break
                for event in events:
                    supervisor.event(event, state, now)
                try:
                    supervisor.model_result(results.get_nowait(), state, time.monotonic())
                except Empty:
                    pass
                if now >= next_action:
                    goals = supervisor.step(state, axes, updated, now, 1/ACTION_HZ)
                    core.put_latest(actions, {"seq": seq, "created_at": time.monotonic(), **goals})
                    row = {"t": elapsed, "seq": seq, "source": supervisor.mode, "arm": supervisor.arm,
                           "epoch": supervisor.epoch, "armed": supervisor.armed, "reason": supervisor.reason,
                           "left": goals["left"].tolist(), "right": goals["right"].tolist(),
                           "left_actual": state["left"]["tcp_pose"], "right_actual": state["right"]["tcp_pose"],
                           "model_seq": supervisor.model_seq, "timing": state["timing"]}
                    log.write(json.dumps(row, ensure_ascii=False)+"\n")
                    label = (supervisor.mode, supervisor.arm, supervisor.epoch, supervisor.reason)
                    if label != previous_label:
                        print(f"t={elapsed:.2f}s source={supervisor.mode} arm={supervisor.arm} epoch={supervisor.epoch}: {supervisor.reason}", flush=True)
                        previous_label = label
                    seq, next_action = seq+1, now+1/ACTION_HZ
                if model is not None and model.is_alive() and supervisor.mode != "human" and now >= next_model:
                    core.put_latest(observations, {"epoch": supervisor.epoch, "seq": observation_seq, "state": state,
                        "anchor": supervisor.anchor, "observed_at": min(state[s]["received_at"] for s in ("left", "right")),
                        "simulate_delay": INPUT_SOURCE == "simulated" and 4.15 < elapsed < 4.8})
                    observation_seq, next_model = observation_seq+1, now+1/MODEL_HZ
                stop.wait(.005)
    except KeyboardInterrupt:
        print("Ctrl+C：停止控制并清理。", flush=True)
    finally:
        stop.set()
        if controller is not None:
            controller.join()  # 不强杀拥有机器人句柄的进程；执行 stopMove/off/disconnect
        if model is not None:
            model.join(timeout=2)
            if model.is_alive():
                model.terminate()  # 只终止无 SDK 句柄、仍卡在推理中的模型进程
                model.join()
        if mouse is not None:
            mouse.close()
        print(f"记录：{log_path}", flush=True)
        try:
            error = errors.get(timeout=.2)
        except Empty:
            if controller is not None and controller.exitcode != 0:
                raise RuntimeError(f"控制进程异常退出 {controller.exitcode}")
        else:
            raise RuntimeError(str(error))


if __name__ == "__main__":
    run()

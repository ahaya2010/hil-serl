"""单臂 SpaceMouse 六轴遥操作：XYZ→末端平移，roll/pitch/yaw→增量四元数。
鼠标和默认世界方向：X 向前、Y 向左、Z 向上；世界增量经 baseFrame 转到机器人基坐标。
内部姿态为 [w,x,y,z]；SDK 实时接口接收行优先 4×4 矩阵，并非四元数数组。
运行即连接指定机械臂；无需按键，回中保持最后目标，Ctrl+C 停止、下使能、断开。
"""
from pathlib import Path
import math
import sys
from threading import Event
import time
import numpy as np

# -------------------- 参数：直接修改这里 --------------------
CONTROL_ROBOT = True
ROBOT_IP = "ROKAE_HOST_UNSET"  # 左臂 .160；右臂 .161
LOCAL_IP = "ROKAE_HOST_UNSET"
SDK_ROOT = Path(__file__).resolve().parents[1] / "xcoresdk_python-v0.7.1.ar_6"
MOUSE_PATH = None
CONTROL_FRAME = "world"  # world：前/左/上；base：机器人基坐标；tool：当前目标 TCP 坐标
# 基坐标相对期望世界的姿态替代值（度），仅用于本脚本 world 模式，不修改控制器。
# 左臂按实测方向推得 Rx=-90°，输入 (x,y,z) 转为基坐标 (x,-z,y)。右臂沿用 SDK。
BASE_RPY_OVERRIDE_DEG = {"ROKAE_HOST_UNSET": (-90., 0., 0.)}
LINEAR_DIRECTION = (1, 1, 1)  # 鼠标 x/y/z 的方向，反向用 -1
ANGULAR_DIRECTION = (1, 1, 1)  # 鼠标 roll/pitch/yaw 的方向，分别绕 X/Y/Z
MAX_LINEAR_SPEED_M_S = (0.1, 0.1, 0.1)  # 每轴最大平移速度，m/s
MAX_ANGULAR_SPEED_DEG_S = (20., 20., 20.)  # 每轴最大旋转速度，度/s；内部换算为 rad/s
DEADZONE = 0.08
FILTER_HZ = 10.  # 控制器滤波截止频率，不是发送频率
INPUT_TIMEOUT = 0.25  # 非零鼠标输入无新轴数据包超过此时间则结束运动，秒
MAX_CALLBACK_GAP = 0.02  # 回调中断超过此时间则结束，不用大 dt 追赶，秒
MAX_TRANSLATION_M = 1.3  # 相对启动 TCP 的目标位移上限；不是环境防碰撞保护
MAX_ROTATION_DEG = 145.  # 相对启动姿态的目标旋转上限
DT = 0.001  # SDK 实时回调规划周期，保持 1 ms

sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk
import pyspacemouse


def check(ec):
    if ec.get("ec") != 0:
        raise RuntimeError(str(ec))


def quat_multiply(a, b):
    """Hamilton 四元数乘法，统一顺序 [w,x,y,z]。"""
    w, x, y, z = a
    W, X, Y, Z = b
    return np.array([w * W - x * X - y * Y - z * Z, w * X + x * W + y * Z - z * Y,
                     w * Y - x * Z + y * W + z * X, w * Z + x * Y - y * X + z * W])


def quat_matrix(q):
    """单位四元数 → 3×3 旋转矩阵，回调中不经过欧拉角。"""
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class SpaceMouseCartesianController:
    def __init__(self):
        self.speed = np.array([*MAX_LINEAR_SPEED_M_S, *np.radians(MAX_ANGULAR_SPEED_DEG_S)])
        self.direction = np.array([*LINEAR_DIRECTION, *ANGULAR_DIRECTION])
        if (self.speed.shape != (6,) or not np.isfinite(self.speed).all() or np.any(self.speed < 0)
                or self.direction.shape != (6,) or not np.isin(self.direction, (-1, 1)).all()
                or CONTROL_FRAME not in ("world", "base", "tool") or not 0 <= DEADZONE < 1
                or not 1 <= FILTER_HZ <= 1000 or DT != 0.001
                or not all(math.isfinite(v) and v > 0 for v in
                           (INPUT_TIMEOUT, MAX_CALLBACK_GAP, MAX_TRANSLATION_M, MAX_ROTATION_DEG))
                or MAX_ROTATION_DEG > 180):
            raise ValueError("请检查顶部方向、速度、周期及范围参数")
        self.robot = sdk.ArRobot()  # SDK：只创建所选单臂句柄
        self.rt = self.mouse = None
        self.ec = {}
        self.connected = self.owned = self.active = self.running = False
        self.first_frame, self.error, self.last_tick = True, None, None
        self.sample = ((0.,) * 6, -math.inf)
        self.finished = Event()  # 回调已生成结束帧；不等同于控制器确认停止。
        self.command = sdk.CartesianPosition()  # SDK：实时笛卡尔目标

    def _wait_power(self, expected):
        for _ in range(100):
            actual = self.robot.powerState(self.ec)
            check(self.ec)
            if actual == expected:
                return
            time.sleep(.05)
        raise TimeoutError(f"上下使能超时：{actual}")

    def connect_and_configure(self):
        # 先打开鼠标；主线程 read() 才触发此输入回调，不在机器人实时回调中读 USB。
        # ROS 仅表示轴约定：X 向前、Y 向左、Z 向上；无需运行 ROS。
        options = dict(dof_callback=self._mouse_motion, axis_convention=pyspacemouse.AxisConvention.ROS)
        self.mouse = pyspacemouse.open_by_path(MOUSE_PATH, **options) if MOUSE_PATH else pyspacemouse.open(**options)
        if self.mouse is None:
            raise RuntimeError("未打开 SpaceMouse")
        self.robot.connectToRobot(ROBOT_IP, LOCAL_IP)  # SDK：连接
        self.connected = True
        state = self.robot.operationState(self.ec)
        check(self.ec)
        dq = self.robot.jointVel(self.ec)
        check(self.ec)
        if (state not in (sdk.OperationState.idle, sdk.OperationState.rtControlling)
                or len(dq) != 7 or not all(math.isfinite(v) and abs(v) <= .01 for v in dq)):
            raise RuntimeError(f"请先结束原控制会话并停止机器人：{state}")
        if CONTROL_FRAME == "world":
            base = self.robot.baseFrame(self.ec)  # SDK：查询基坐标相对世界坐标的位姿，不修改安装参数
            check(self.ec)
            if len(base) != 6 or not np.isfinite(base).all():
                raise ValueError("baseFrame 无效，不能转换世界坐标输入")
            effective_base = list(base)
            override = BASE_RPY_OVERRIDE_DEG.get(ROBOT_IP)
            if override is not None:
                rpy = np.radians(override)
                if rpy.shape != (3,) or not np.isfinite(rpy).all():
                    raise ValueError("BASE_RPY_OVERRIDE_DEG 必须为三个有限角度（度）")
                effective_base[3:] = rpy.tolist()  # 替代安装旋转，不与 SDK 返回值重复叠加
            base_in_world = np.asarray(sdk.utility.postureToTransArray(effective_base)).reshape(4, 4)
            self.world_to_base = base_in_world[:3, :3].T  # 逆旋转：世界速度 → 基坐标速度
            print(f"世界方向约定：X前/Y左/Z上；读取 baseFrame={list(base)}；"
                  f"本脚本使用 RPY(度)={np.degrees(effective_base[3:]).tolist()}", flush=True)
        self.owned = True
        self.robot.setOperateMode(sdk.OperateMode.automatic, self.ec)
        self.robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, self.ec)
        self.rt = self.robot.getRtMotionController()  # SDK：实时运动控制器
        self.robot.clearServoAlarm(self.ec)
        check(self.ec)  # SDK：上电前清除伺服报警
        self.rt.automaticErrorRecovery(self.ec)
        check(self.ec)  # SDK：恢复实时运动错误
        self.rt.setFilterFrequency(FILTER_HZ, FILTER_HZ, FILTER_HZ, self.ec)
        check(self.ec)

        # 复用当前 SDK 工具组的 TCP，明确设置 RT TCP；不改变负载、基坐标或工具组。
        toolset = self.robot.toolset(self.ec)
        check(self.ec)
        tcp = np.asarray(sdk.utility.postureToTransArray(list(toolset.end.trans) + list(toolset.end.rpy))).reshape(4, 4)
        if not np.isfinite(tcp).all():
            raise ValueError("当前 TCP 配置无效")
        self.rt.setEndEffectorFrame(tcp.ravel().tolist(), self.ec)
        check(self.ec)
        self.robot.setPowerState(True, self.ec)
        check(self.ec)  # SDK：上使能
        self._wait_power(sdk.PowerState.on)

        # 读取实际法兰，计算当前 TCP 在机器人基坐标系中的位姿作为首帧。
        reference = self.robot.cartPosture(sdk.CoordinateType.flangeInBase, self.ec)
        check(self.ec)
        # Frame.pos 与 trans/rpy 是独立字段，普通查询后不能盲目读取 reference.pos。
        flange = np.asarray(sdk.utility.postureToTransArray(list(reference.trans) + list(reference.rpy))).reshape(4, 4)
        initial = flange @ tcp
        if not np.isfinite(initial).all() or (reference.hasElbow and not math.isfinite(reference.elbow)):
            raise ValueError("起始位姿或臂角无效")
        self.position = initial[:3, 3].copy()  # m
        rpy = sdk.utility.transArrayToPosture(initial.ravel().tolist())[3:]
        self.quaternion = np.asarray(sdk.utility.eulerToQuaternion(rpy))  # SDK：返回 [w,x,y,z]
        self.quaternion /= np.linalg.norm(self.quaternion)

        if not np.allclose(quat_matrix(self.quaternion), initial[:3, :3], atol=1e-8):
            raise RuntimeError("初始四元数与 SDK 旋转矩阵不一致")

        self.home_position, self.home_quaternion = self.position.copy(), self.quaternion.copy()
        self.command.pos = initial.ravel().tolist()  # SDK：行优先 16 元素矩阵，平移单位 m
        self.command.elbow, self.command.hasElbow = reference.elbow, reference.hasElbow
        self.command.confData, self.command.external = list(reference.confData), list(reference.external)
        print(f"{ROBOT_IP} 当前 TCP(m)={self.position.tolist()}，姿态(wxyz)={self.quaternion.tolist()}", flush=True)

    def _mouse_motion(self, state):
        # 仅真实轴数据包刷新时间；重复读到缓存不会延长非零指令有效期。
        # AxisConvention.ROS 已转换六轴：不要再手动交换 x/y 或 roll/pitch。
        axes = (state.x, state.y, state.z, state.roll, state.pitch, state.yaw)
        self.sample = (axes, time.monotonic())

    def _control_loop(self):
        """SDK 名义上每 1 ms 调用；只算目标并返回，不读 USB、不打印、不 sleep。"""
        try:
            now = time.monotonic()
            if not self.running:
                self.command.setFinished()
                self.finished.set()
                return self.command
            if self.first_frame:
                self.first_frame, self.last_tick = False, now
                return self.command  # 首帧原样返回实际起点，避免初始跳变
            if now - self.last_tick > MAX_CALLBACK_GAP:
                raise RuntimeError("实时回调间隔超限；停止，不追赶补发")
            self.last_tick = now
            axes, updated = self.sample
            u = np.asarray(axes, dtype=float)
            if u.shape != (6,) or not np.isfinite(u).all():
                raise ValueError("鼠标六轴输入无效")
            if np.max(np.abs(u)) > DEADZONE and now - updated > INPUT_TIMEOUT:
                raise RuntimeError("鼠标非零输入已失效")
            u = np.clip(u, -1., 1.)
            u = np.sign(u) * np.maximum(np.abs(u) - DEADZONE, 0.) / (1. - DEADZONE)
            if not np.any(u):
                return self.command  # 回中：不继续积分，保持最后目标；滤波/实机仍有跟随时间
            velocity = u * self.direction * self.speed
            if CONTROL_FRAME == "world":
                # 平移速度、角速度使用同一个逆旋转；速度为增量，不加基座平移偏移。
                velocity[:3] = self.world_to_base @ velocity[:3]
                velocity[3:] = self.world_to_base @ velocity[3:]
            dp = velocity[:3] * DT
            rotvec = velocity[3:] * DT  # 旋转向量 = 角速度(rad/s) × 周期(s)
            angle = float(np.linalg.norm(rotvec))
            scale = math.sin(angle / 2.) / angle if angle > 1e-12 else .5
            delta_q = np.r_[math.cos(angle / 2.), rotvec * scale]  # 增量四元数，不是绝对欧拉角
            if CONTROL_FRAME in ("world", "base"):
                position = self.position + dp
                quaternion = quat_multiply(delta_q, self.quaternion)  # 基坐标旋转：左乘
            else:
                position = self.position + quat_matrix(self.quaternion) @ dp
                quaternion = quat_multiply(self.quaternion, delta_q)  # TCP 局部旋转：右乘

            quaternion /= np.linalg.norm(quaternion)
            rotation = 2 * math.acos(float(np.clip(abs(quaternion @ self.home_quaternion), 0., 1.)))
            if (np.linalg.norm(position - self.home_position) > MAX_TRANSLATION_M
                    or rotation > math.radians(MAX_ROTATION_DEG)):
                raise RuntimeError("目标超过本次遥操作范围；停止并保持最后合法目标")
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = quat_matrix(quaternion), position
            self.command.pos = transform.ravel().tolist()  # SDK 实际接收矩阵，不直接接收四元数
            self.position, self.quaternion = position, quaternion
        except Exception as exc:
            self.error, self.running = str(exc), False
            self.command.setFinished()  # SDK：结束本次实时运动；主线程随后下使能
            self.finished.set()
        return self.command  # SDK 自动发送返回值，无需再调 sendCommand()

    def start_control(self):
        print(f"SpaceMouse 六轴控制 TCP；坐标系={CONTROL_FRAME}。回中保持，Ctrl+C 退出。", flush=True)
        self.running = True
        self.rt.setControlLoopCar(self._control_loop)  # SDK：注册笛卡尔实时回调
        self.active = True
        self.rt.startMove(sdk.RtControllerMode.cartesianPosition)  # SDK：笛卡尔位置控制
        self.rt.startLoop(False)  # SDK：后台持续调度；不是只运行一帧
        while self.running:
            self.mouse.read()  # 真实包触发 _mouse_motion()，更新回调使用的缓存
            if self.rt.hasMotionError():
                # 原始实时异常由 stop() 中的 stopLoop 取回，必须先下使能。
                raise RuntimeError("控制器报告实时运动错误")
            time.sleep(.001)
        if self.error:
            raise RuntimeError(self.error)

    def stop(self):
        self.running = False
        errors = []

        def attempt(label, action):
            print(f"退出：{label}……", flush=True)
            try:
                action()
            except Exception as exc:
                errors.append(f"{label}: {exc}")
                print(f"退出：{label}失败：{exc}", flush=True)

        if self.active:
            # Event.wait 释放 GIL，让 Python 回调先返回结束帧。
            # 立即进入 native stopLoop 的线程等待可能阻塞仍需 GIL 的回调。
            print("退出：等待实时回调结束……", flush=True)
            if self.finished.wait(timeout=.5):
                time.sleep(.01)  # 事件在回调返回前设置，给 SDK 时间接收返回值。
            else:
                print("退出：0.5 秒内未观察到结束帧，继续停止和下使能。", flush=True)
            attempt("stopMove", self.rt.stopMove)
        if self.owned:
            def power_off():
                self.robot.setPowerState(False, self.ec)
                check(self.ec)
                self._wait_power(sdk.PowerState.off)
                print("退出：已确认下使能。", flush=True)

            attempt("下使能", power_off)
        if self.active:
            # 即便 SDK 在这里阻塞，前面也已经尝试停止并确认下使能。
            attempt("stopLoop", self.rt.stopLoop)
        if self.owned:
            def idle():
                self.robot.setMotionControlMode(sdk.MotionControlMode.Idle, self.ec)
                check(self.ec)

            attempt("切换 Idle", idle)
        if self.connected:
            def disconnect():
                self.robot.disconnectFromRobot(self.ec)
                check(self.ec)

            attempt("断开机器人", disconnect)
        if self.mouse is not None:
            attempt("关闭 SpaceMouse", self.mouse.close)
        if errors:
            raise RuntimeError("退出清理失败：" + " ".join(errors))
        print("退出清理完成。", flush=True)


if __name__ == "__main__":
    if CONTROL_ROBOT:
        controller = SpaceMouseCartesianController()
        try:
            controller.connect_and_configure()
            controller.start_control()
        except KeyboardInterrupt:
            print("收到 Ctrl+C，正在停止……", flush=True)
        except Exception as exc:
            print(f"控制失败，正在停止：{exc}", flush=True)
            raise
        finally:
            controller.stop()
    else:
        print("CONTROL_ROBOT=False，未连接实机。")

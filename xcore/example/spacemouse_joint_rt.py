"""单臂 SpaceMouse 基本 SDK 示例：X→J5，Y→J6，Z→J7，J1–J4 保持。
先退出其他控制程序。运行后 XYZ 直接控制 J5–J7，无需按键；回中保持最后目标角度。
Ctrl+C 停止实时控制、下使能并断开；回中不会下使能。
参数在顶部修改。保留你当前的右臂 IP 和实机开关；本文件不自动回零。
"""
from pathlib import Path
import math
import sys
import time

# -------------------- 参数 --------------------
CONTROL_ROBOT = True  # 运行脚本会连接实机；False 则直接退出
ROBOT_IP = "ROKAE_HOST_UNSET"  # 当前右臂；左臂为 ROKAE_HOST_UNSET
LOCAL_IP = "ROKAE_HOST_UNSET"
SDK_ROOT = Path(__file__).resolve().parents[1] / "xcoresdk_python-v0.7.1.ar_6"
MOUSE_PATH = None  # 自动选择，或填写 /dev/hidrawN
DIRECTION = (1, 1, 1)  # X→J5、Y→J6、Z→J7；反向用 -1
MAX_SPEED_DEG_S = (15., 15., 15.)  # 三个关节的最大速度，度/秒
DEADZONE = 0.08  # XYZ 在此范围内视为回中，不再累加目标角度
FILTER_HZ = 10.  # SDK 控制器滤波截止频率
INPUT_TIMEOUT = 0.25  # 非零鼠标输入失效后停止
DT = 0.001  # SDK 关节回调规划周期，保持 1 ms

sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk
import pyspacemouse


def check(ec):
    if ec.get("ec") != 0:
        raise RuntimeError(str(ec))


class SpaceMouseController:
    def __init__(self):
        self.robot = sdk.ArRobot()  # SDK：创建单臂句柄
        self.rt = self.mouse = None
        self.ec = {}
        self.connected = self.owned = self.active = self.running = False
        self.first_frame, self.error = True, None
        self.motion_at = -math.inf
        self.sample = ((0., 0., 0.), -math.inf)  # XYZ、最后一个真实轴数据包的时间
        self.speed = tuple(math.radians(v) for v in MAX_SPEED_DEG_S)
        self.command = sdk.JointPosition()

    def _wait_power(self, expected):
        for _ in range(100):
            actual = self.robot.powerState(self.ec)  # SDK：确认使能状态
            check(self.ec)
            if actual == expected:
                return
            time.sleep(.05)
        raise TimeoutError(f"上下使能超时：{actual}")

    def connect_and_configure(self):
        self.robot.connectToRobot(ROBOT_IP, LOCAL_IP)  # SDK：连接指定机械臂
        self.connected = True
        state = self.robot.operationState(self.ec)  # SDK：读取当前运行状态
        print("连接后运行状态：", state, flush=True)
        self.owned = True
        self.robot.setOperateMode(sdk.OperateMode.automatic, self.ec)  # SDK：自动模式
        self.robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, self.ec)
        self.rt = self.robot.getRtMotionController()  # SDK：实时控制句柄

        # 每次上使能前先清错；任一步失败立即退出，不继续上使能。
        self.robot.clearServoAlarm(self.ec)  # SDK：清除伺服报警
        self.rt.automaticErrorRecovery(self.ec)  # SDK：请求恢复实时运动错误
        self.rt.setFilterFrequency(FILTER_HZ, FILTER_HZ, FILTER_HZ, self.ec)
        self.robot.setPowerState(True, self.ec)  # SDK：上使能
        self._wait_power(sdk.PowerState.on)
        self.q = list(self.robot.jointPos(self.ec))  # SDK：以当前七轴角度作为起点
        if len(self.q) != 7 or not all(math.isfinite(v) for v in self.q):
            raise ValueError("需要七个有效关节角")
        self.command.joints = self.q.copy()
        options = dict(dof_callback=self._mouse_motion, axis_convention=pyspacemouse.AxisConvention.HID_Z_UP)
        self.mouse = pyspacemouse.open_by_path(MOUSE_PATH, **options) if MOUSE_PATH else pyspacemouse.open(**options)

    def _mouse_motion(self, state):
        self.motion_at = time.monotonic()  # 只有真实轴数据包刷新时间，缓存读取不刷新

    def _control_loop(self):
        """由 SDK 每 1 ms 调用；只计算并返回关节目标，不读取 USB、不 sleep。"""
        try:
            now = time.monotonic()
            xyz, updated = self.sample
            if not self.running:
                self.command.setFinished()  # SDK：标记本次运动结束
                return self.command
            if self.first_frame:
                self.first_frame = False
                return self.command  # 首帧从当前关节角开始
            if not all(math.isfinite(v) for v in xyz):
                raise ValueError("鼠标数据无效")
            if max(abs(v) for v in xyz) > DEADZONE and now - updated > INPUT_TIMEOUT:
                raise RuntimeError("鼠标输入已失效")
            for i, value in enumerate(xyz):
                value = max(-1., min(1., value))
                value = math.copysign(max(abs(value) - DEADZONE, 0.) / (1 - DEADZONE), value)
                # 回中时 value=0，保持最后目标角度；继续回调以便再次推动。
                self.q[4 + i] += DIRECTION[i] * self.speed[i] * value * DT
            self.command.joints = self.q.copy()  # SDK：完整七轴目标，J1–J4 不改变

        except Exception as exc:
            self.error, self.running = str(exc), False
            self.command.setFinished()
        return self.command  # SDK 自动发送，不另调 sendCommand

    def start_control(self):
        # 控制台输出放在实时调度开始前，避免启动时被打印阻塞。
        print("XYZ 直接控制 J5/J6/J7；回中保持，Ctrl+C 停止、下使能并断开。", flush=True)
        self.running = True
        self.rt.setControlLoopJoi(self._control_loop)  # SDK：注册关节实时回调
        self.active = True
        self.rt.startMove(sdk.RtControllerMode.jointPosition)  # SDK：关节位置控制
        self.rt.startLoop(False)  # SDK：非阻塞启动持续回调
        while self.running:
            state = self.mouse.read()  # 主线程读取鼠标，回调使用缓存
            self.sample = ((state.x, state.y, state.z), self.motion_at)
            print(self.sample, flush=True)
            if self.rt.hasMotionError():
                raise RuntimeError("控制器报告实时运动错误")
            time.sleep(.001)  # 仅为鼠标轮询让出 CPU
        if self.error:
            raise RuntimeError(self.error)

    def stop(self):
        self.running = False
        errors = []
        if self.active:
            for action in (self.rt.stopMove, self.rt.stopLoop):  # SDK：停止运动、停止调度
                try:
                    action()
                except Exception as exc:
                    errors.append(str(exc))
        if self.owned:
            try:
                self.robot.setPowerState(False, self.ec)  # SDK：下使能
                check(self.ec)
                self._wait_power(sdk.PowerState.off)
                self.robot.setMotionControlMode(sdk.MotionControlMode.Idle, self.ec)
                check(self.ec)
            except Exception as exc:
                errors.append(str(exc))
        if self.connected:
            try:
                self.robot.disconnectFromRobot(self.ec)  # SDK：断开连接
                check(self.ec)
            except Exception as exc:
                errors.append(str(exc))
        if self.mouse is not None:
            self.mouse.close()
        if errors:
            raise RuntimeError("清理失败：" + "; ".join(errors))


if __name__ == "__main__":
    if CONTROL_ROBOT:
        controller = SpaceMouseController()
        try:
            controller.connect_and_configure()
            controller.start_control()
        except KeyboardInterrupt:
            print("正在停止……")
        finally:
            controller.stop()
    else:
        print("CONTROL_ROBOT=False，未连接实机。")

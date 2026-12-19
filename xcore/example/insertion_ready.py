"""左臂插拔预备位置；不连接、不控制右臂。

用法：python insertion_ready.py 或 python insertion_ready.py 3 2 1 0.05 0.05 0
默认读取同目录 recover_joint.py 的 LEFT_IP/LOCAL_IP；环境变量和命令行可覆盖。
省略六个位置参数恢复已保存的固定关节位置，不重新采集当前位置。
顺序：左、前、上（cm）、roll、yaw、heading（rad）。后三项按 X/Y/Z
转角解释，即标准 roll/pitch/yaw；正方向按左臂基坐标系右手定则。
每轴分别限幅 ±10 cm / ±0.10 rad，不限制合成位移的模长。
固定位置保存在 configs/local/insertion_ready_pose.json，正常运行只读该文件。
更新预备位置后，无参数或六个零参数均直接使用该文件的 joint_rad，
非零偏移也以同一文件保存的末端位姿和轴配置为基准。
采用关节运动恢复，末端路径不是直线；运行前确认路径无障碍。
"""

import argparse
import ast
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np


TRANSLATION_LIMIT = 10.0  # 命令行输入 cm
ROTATION_LIMIT = 0.10
JOINT_SPEED = 0.1
JOINT_TOL = math.radians(0.05)
STATE_TIMEOUT = 10.0
MOVE_TIMEOUT = 60.0
DEFAULT_POSE_FILE = Path(__file__).resolve().parents[2] / "configs/local/insertion_ready_pose.json"


def load_reference(path):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"固定位置文件不存在：{path}；不能用当前位置替代，请恢复已采集的文件") from exc
    if data.get("version") != 1:
        raise ValueError("固定位置文件版本不支持")
    for key, size in (("joint_rad", 7), ("flange_in_base", 6), ("tcp_in_flange", 6), ("end_in_ref", 6)):
        values = data.get(key, [])
        if len(values) != size or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
            raise ValueError(f"固定位置文件中的 {key} 无效")
    if (not isinstance(data.get("has_elbow"), bool)
            or not math.isfinite(data.get("elbow", float("nan")))
            or len(data.get("conf_data", [])) != 8
            or not all(isinstance(v, int) for v in data["conf_data"])
            or not all(math.isfinite(v) for v in data.get("external", [float("nan")]))):
        raise ValueError("固定位置文件中的臂角或轴配置无效")
    return data


def parse_offsets(values):
    if len(values) != 6:
        raise ValueError("需要六个参数：左 前 上 roll yaw heading")
    try:
        offsets = [float(value) for value in values]
    except (TypeError, ValueError) as exc:
        raise ValueError("六个参数必须是数字") from exc
    for name, value, limit, unit in zip(
        ("左", "前", "上", "roll(X)", "yaw(Y/pitch)", "heading(Z/yaw)"),
        offsets,
        [TRANSLATION_LIMIT] * 3 + [ROTATION_LIMIT] * 3,
        ["cm"] * 3 + ["rad"] * 3,
    ):
        if not math.isfinite(value) or abs(value) > limit:
            raise ValueError(f"{name}={value} 超限或非有限数，允许范围 ±{limit} {unit}")
    return offsets


def offset_pose(home, offsets, utility):
    """基坐标系平移与固定轴旋转增量，不围绕基坐标原点旋转 TCP 位置。"""
    left, front, up, roll, yaw, heading = parse_offsets(offsets)
    target = home.copy()
    target[:3, 3] += np.asarray([front, left, up]) / 100.0
    delta = np.asarray(utility.postureToTransArray(
        [0.0, 0.0, 0.0, roll, yaw, heading]
    )).reshape(4, 4)
    target[:3, :3] = delta[:3, :3] @ home[:3, :3]
    return target


class InsertionReady:
    def __init__(self, sdk, left_ip, local_ip, reference):
        self.sdk = sdk
        self.left_ip, self.local_ip = left_ip, local_ip
        self.robot = sdk.ArRobot()
        self.connected = False
        self.owned = False
        self.home = None
        self.saved = reference
        if self.saved.get("left_ip") != left_ip:
            raise ValueError("固定位置文件与指定左臂地址不匹配")

    def call(self, method, *args):
        ec = {}
        result = method(*args, ec)
        if ec.get("ec") != 0:
            raise RuntimeError(f"{method.__name__}: {ec}")
        return result

    def wait_state(self, read, expected):
        deadline = time.monotonic() + STATE_TIMEOUT
        while time.monotonic() < deadline:
            actual = self.call(read)
            if actual == expected:
                return
            time.sleep(0.05)
        raise TimeoutError(f"状态切换超时：期望 {expected}，实际 {actual}")

    def matrix(self, pose):
        values = list(pose.trans) + list(pose.rpy)
        if len(values) != 6 or not all(math.isfinite(v) for v in values):
            raise ValueError("SDK 返回了无效位姿")
        return np.asarray(self.sdk.utility.postureToTransArray(values)).reshape(4, 4)

    def start(self):
        sdk, robot = self.sdk, self.robot
        robot.connectToRobot(self.left_ip, self.local_ip)
        self.connected = True
        if self.call(robot.operationState) != sdk.OperationState.idle:
            raise RuntimeError("请先停止左臂并退出其他控制程序，再恢复固定位置")
        self.toolset = self.call(robot.toolset)
        self.base = self.call(robot.baseFrame)
        if len(self.base) != 6 or not all(math.isfinite(v) for v in self.base):
            raise ValueError("SDK 返回了无效基坐标系")
        self.tcp = self.matrix(self.toolset.end)
        self.tcp_inverse = np.linalg.inv(self.tcp)
        saved_tcp = np.asarray(sdk.utility.postureToTransArray(self.saved["tcp_in_flange"])).reshape(4, 4)
        if not np.allclose(self.tcp, saved_tcp, atol=1e-8, rtol=0):
            raise ValueError("当前 TCP 配置与保存位置时不同，请恢复对应工具配置")
        self.reference = sdk.CartesianPosition(self.saved["end_in_ref"])
        self.reference.elbow = self.saved["elbow"]
        self.reference.hasElbow = self.saved["has_elbow"]
        self.reference.confData = self.saved["conf_data"]
        self.reference.external = self.saved["external"]
        self.home_joints = list(self.saved["joint_rad"])
        self.home = np.asarray(sdk.utility.postureToTransArray(
            self.saved["flange_in_base"]
        )).reshape(4, 4) @ saved_tcp
        print(f"固定位置采集时间：{self.saved.get('captured_at', '未知')}", flush=True)
        print(f"左臂固定关节位置(rad)：{self.home_joints}", flush=True)
        print("左臂固定关节位置(deg，J1–J7)："
              + ", ".join(f"{math.degrees(value):.6f}" for value in self.home_joints), flush=True)
        print("左/前/上=基坐标 +Y/+X/+Z，单位 cm；roll/yaw/heading=X/Y/Z，单位 rad。", flush=True)
        self.owned = True
        self.call(robot.setPowerState, False)
        self.wait_state(robot.powerState, sdk.PowerState.off)
        self.call(robot.setMotionControlMode, sdk.MotionControlMode.NrtCommandMode)
        self.wait_state(robot.operationState, sdk.OperationState.idle)
        self.call(robot.setOperateMode, sdk.OperateMode.automatic)
        self.call(robot.clearServoAlarm)
        self.call(robot.moveReset)
        self.call(robot.setPowerState, True)
        self.wait_state(robot.powerState, sdk.PowerState.on)

    def command_pose(self, target):
        # MoveL 使用当前工具/参考坐标；输入偏移则始终在左臂基坐标系定义。
        flange = self.sdk.utility.transArrayToPosture(
            (target @ self.tcp_inverse).ravel().tolist()
        )
        pose = self.sdk.CartesianPosition(self.sdk.utility.FlanInBaseToEndInRef(
            self.base, self.toolset, flange
        ))
        pose.elbow, pose.hasElbow = self.reference.elbow, self.reference.hasElbow
        pose.confData = list(self.reference.confData)
        pose.external = list(self.reference.external)
        return pose

    def move_to(self, target, target_joints=None):
        sdk, robot = self.sdk, self.robot
        if self.call(robot.operationState) != sdk.OperationState.idle:
            raise RuntimeError("左臂不是 idle，不能下发新的预备位置")
        if target_joints is None:
            # 保留采集时臂角/轴配置，按偏移后位姿求逆解，再执行关节运动。
            target_joints = self.call(robot.model().calcIk, self.command_pose(target), self.toolset)
        if len(target_joints) != 7 or not all(math.isfinite(v) for v in target_joints):
            raise ValueError("目标逆解必须是七个有限关节角")
        self.call(robot.moveReset)
        command = sdk.MoveAbsJCommand(list(target_joints), 100.0, 0.0)
        command.jointSpeed = JOINT_SPEED
        self.call(robot.moveAppend, [command], sdk.PyString())
        self.call(robot.moveStart)
        deadline = time.monotonic() + MOVE_TIMEOUT
        while time.monotonic() < deadline:
            state = self.call(robot.operationState)
            joints = self.call(robot.jointPos)
            joints_arrived = (len(joints) == 7 and all(math.isfinite(v) for v in joints)
                              and max(abs(a - b) for a, b in zip(joints, target_joints)) <= JOINT_TOL)
            # MoveAbsJ 的完成依据是实测关节角和 idle。SDK 模型正解与控制器
            # 笛卡尔反馈存在标定差异，不能用两者的严格相等代替关节到位判断。
            if joints_arrived and state == sdk.OperationState.idle:
                print(f"左臂到位关节反馈(rad)：{list(joints)}", flush=True)
                return
            time.sleep(0.05)
        raise TimeoutError("左臂未在限定时间内到位")

    def apply(self, values):
        try:
            offsets = parse_offsets(values)
        except ValueError as exc:
            print(f"输入错误：{exc}；恢复到已保存的固定默认位置。", file=sys.stderr, flush=True)
            self.move_to(self.home, self.home_joints)
            print("左臂已恢复默认位置。", flush=True)
            return False
        self.move_to(offset_pose(self.home, offsets, self.sdk.utility),
                     self.home_joints if not any(offsets) else None)
        print("左臂已到预备位置。", flush=True)
        return True

    def close(self):
        errors = []
        if self.connected:
            if self.owned:
                for action in (
                    lambda: self.call(self.robot.stop),
                    lambda: self.call(self.robot.setPowerState, False),
                    lambda: self.wait_state(self.robot.powerState, self.sdk.PowerState.off),
                ):
                    try:
                        action()
                    except Exception as exc:
                        errors.append(str(exc))
            try:
                self.call(self.robot.disconnectFromRobot)
            except Exception as exc:
                errors.append(str(exc))
            self.connected = False
        if errors:
            raise RuntimeError("左臂清理失败，请现场确认停止状态：" + "; ".join(errors))


def read_default_ips():
    """只读取地址常量，不导入或执行 recover_joint.py（包括其 SDK 导入）。"""
    source = Path(__file__).with_name("recover_joint.py")
    defaults = {}
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return defaults
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for target in node.targets:
                if (isinstance(target, ast.Name)
                        and target.id in ("LEFT_IP", "LOCAL_IP")
                        and isinstance(node.value.value, str)):
                    defaults[target.id] = node.value.value
    return defaults


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    defaults = read_default_ips()
    parser.add_argument("--left-ip", default=os.environ.get("XCORE_LEFT_IP", defaults.get("LEFT_IP")))
    parser.add_argument("--local-ip", default=os.environ.get("XCORE_LOCAL_IP", defaults.get("LOCAL_IP")))
    parser.add_argument("--pose-file", type=Path, default=DEFAULT_POSE_FILE, help="已保存的固定位置文件")
    parser.add_argument("offsets", nargs="*", help="左 前 上 roll yaw heading，单位 cm/rad；省略则回固定位置")
    args = parser.parse_args(argv)
    if not args.left_ip or not args.local_ip or args.left_ip == args.local_ip:
        parser.error("请在 recover_joint.py 中设置 LEFT_IP/LOCAL_IP，或通过命令行/环境变量设置不同的地址")
    return args


def main(argv=None):
    args = parse_args(argv)
    reference = load_reference(args.pose_file)
    print(f"固定位置文件：{args.pose_file.resolve()}", flush=True)
    sdk_root = Path(__file__).resolve().parents[1] / "xcoresdk_python-v0.7.1.ar_6"
    sys.path.insert(0, str(sdk_root))
    from Release.linux import xCoreSDK_python as sdk

    session = InsertionReady(sdk, args.left_ip, args.local_ip, reference)
    try:
        session.start()
        return 0 if session.apply(args.offsets or [0] * 6) else 2
    finally:
        session.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("已中断。", file=sys.stderr)
        sys.exit(130)
    except Exception as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        sys.exit(1)

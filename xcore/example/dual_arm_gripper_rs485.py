"""AG-160-95：电脑 → AR 控制器 → 腕部 xPanel RS485 → 夹爪。
直接修改顶部参数；默认只读状态。init/open/close/move 会让夹爪运动。
独立运行前退出其他机器人控制程序；SDK 断开连接可能停止机械臂运动。
"""
from pathlib import Path
import math
import sys
import time

# -------------------- 在这里修改 --------------------
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"
LEFT_SLAVE_ID = 1               # 夹爪出厂默认值，尚未确认现场设置
RIGHT_SLAVE_ID = 1              # 两臂各有独立 485 总线，可以同为 1

LEFT_ACTION = "status"         # status / init / open / close / move / skip
RIGHT_ACTION = "status"        # skip：不连接这一侧控制器
LEFT_POSITION = 500             # move 的目标：0 闭合，1000 张开；不是 mm
RIGHT_POSITION = 500
LEFT_FORCE_PERCENT = 20         # AG 手册范围 20～100%，不是牛顿
RIGHT_FORCE_PERCENT = 20

INIT_TIMEOUT = 10.0             # 初始化反馈等待时间，秒
MONITOR_SECONDS = 3.0           # 开合后观察状态的时间；不是运动时长/到位保证
POLL_SECONDS = 0.1              # 反馈查询间隔；不是机械臂实时控制周期
CRC_REVERSE = False
# 夹爪出厂串口：115200、8 数据位、无校验、1 停止位；腕部设置必须匹配。
# 当前 SDK 没有 xPanelRS485Init 绑定，这里沿用控制器已有串口配置。
SDK_ROOT = Path(__file__).resolve().parents[1] / "xcoresdk_python-v0.7.1.ar_6"
sys.path.insert(0, str(SDK_ROOT))
from Release.linux import xCoreSDK_python as sdk


def check(ec, operation):
    if ec.get("ec") != 0:
        raise RuntimeError(f"{operation}: {ec}")


def read_registers(robot, slave_id, address, count=1):
    """SDK 负责 Modbus 帧和 CRC；可复用现有机器人句柄。"""
    data = sdk.PyTypeVectorInt([65535] * count)  # 输入/输出容器，不能用普通 list 代替
    ec = {}
    # AG 手册：03 读单个寄存器，04 读连续寄存器。
    robot.XPRWModbusRTUReg(slave_id, 0x03 if count == 1 else 0x04,
                          address, "uint16", count, data, CRC_REVERSE, ec)
    check(ec, f"从站 {slave_id} 读取 0x{address:04X}")
    values = list(data.content())
    if len(values) != count or any(not 0 <= v < 65535 for v in values):
        raise RuntimeError(f"0x{address:04X} 反馈缺失/无效：{values}")
    return values


def write_register(robot, slave_id, address, value):
    data = sdk.PyTypeVectorInt([int(value)])
    ec = {}
    # SDK：06 写一个 16 位寄存器；返回成功仅表示通信调用成功。
    robot.XPRWModbusRTUReg(slave_id, 0x06, address, "uint16", 1,
                          data, CRC_REVERSE, ec)
    check(ec, f"从站 {slave_id} 写入 0x{address:04X}={value}")


def read_state(robot, slave_id):
    """返回给 RL 的夹爪反馈；position 为千分比，grip 不是接触力测量。"""
    init, grip, position = read_registers(robot, slave_id, 0x0200, 3)
    if init not in (0, 1, 2) or grip not in (0, 1, 2, 3) or not 0 <= position <= 1000:
        raise RuntimeError(f"夹爪反馈范围异常：{init}, {grip}, {position}")
    return {"initialized": init, "grip": grip, "position": position,
            "received_at": time.monotonic()}  # 主机收到结果的时间，非设备采样时间


def validate(slave_id, action, position, force):
    if type(slave_id) is not int or not 1 <= slave_id <= 247:
        raise ValueError("SLAVE_ID 必须是 1～247 的整数，不能用广播地址 0")
    if action not in ("status", "init", "open", "close", "move", "skip"):
        raise ValueError(f"未知 ACTION：{action}")
    if type(position) is not int or not 0 <= position <= 1000:
        raise ValueError("POSITION 必须是 0～1000 的整数")
    if type(force) is not int or not 20 <= force <= 100:
        raise ValueError("FORCE_PERCENT 必须是 20～100 的整数")


def preflight(robot, slave_id, action, label):
    if robot is None:
        return
    state = read_state(robot, slave_id)
    io_mode = read_registers(robot, slave_id, 0x0402)[0]
    if io_mode not in (0, 1):
        raise RuntimeError(f"{label} IO 模式反馈无效：{io_mode}")
    print(f"{label}：{state}，IO 模式={io_mode}（0 才支持本脚本的位置控制）", flush=True)
    if action == "status":
        return
    if io_mode != 0:
        raise RuntimeError(f"{label}夹爪处于 IO 模式；请先在夹爪配置中关闭 IO 模式，不自动改写")
    if action != "init" and state["initialized"] != 1:
        raise RuntimeError(f"{label}未完成初始化；先将这一侧 ACTION 改为 'init' 运行")


def initialize_gripper(robot, slave_id):
    """单方向回零会运动；不做 A5 全行程重新标定。已初始化则跳过。"""
    state = read_state(robot, slave_id)
    if state["initialized"] == 0:
        write_register(robot, slave_id, 0x0100, 1)  # SDK 转发：启动夹爪初始化
    deadline = time.monotonic() + INIT_TIMEOUT
    while state["initialized"] != 1:
        if time.monotonic() >= deadline:
            raise TimeoutError(f"从站 {slave_id} 初始化超时：{state}；超时不代表夹爪已停止")
        time.sleep(POLL_SECONDS)
        state = read_state(robot, slave_id)
    return state


def set_target(robot, slave_id, position, force_percent):
    """供 RL 复用：夹爪须已初始化且 IO 模式关闭。仅下发，不等待完成。"""
    validate(slave_id, "move", position, force_percent)
    write_register(robot, slave_id, 0x0101, force_percent)  # 设置夹持力百分比
    write_register(robot, slave_id, 0x0103, position)       # 设置目标位置，触发夹爪运动


def send_action(robot, slave_id, action, position, force):
    if action in ("status", "skip"):
        return
    if action == "init":
        print("初始化结果：", initialize_gripper(robot, slave_id), flush=True)
    else:
        target = {"open": 1000, "close": 0}.get(action, position)
        set_target(robot, slave_id, target, force)
        print(f"从站 {slave_id} 已下发目标={target}，力={force}%；尚未确认完成", flush=True)


def run():
    validate(LEFT_SLAVE_ID, LEFT_ACTION, LEFT_POSITION, LEFT_FORCE_PERCENT)
    validate(RIGHT_SLAVE_ID, RIGHT_ACTION, RIGHT_POSITION, RIGHT_FORCE_PERCENT)
    for value in (INIT_TIMEOUT, MONITOR_SECONDS, POLL_SECONDS):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("等待/查询时间必须是有限正数")
    if LEFT_ACTION != "skip" and RIGHT_ACTION != "skip" and LEFT_IP == RIGHT_IP:
        raise ValueError("左右 IP 相同；本脚本按两台独立控制器连接")
    print("先退出其他机器人控制程序；本脚本不使能机械臂，断开 SDK 可能停止机械臂运动。")
    left_robot = right_robot = None
    try:
        # SDK：左右独立句柄、独立连接。夹爪靠腕部供电，不需要机械臂伺服上使能。
        if LEFT_ACTION != "skip":
            left_robot = sdk.ArRobot()
            left_robot.connectToRobot(LEFT_IP, LOCAL_IP)
        if RIGHT_ACTION != "skip":
            right_robot = sdk.ArRobot()
            right_robot.connectToRobot(RIGHT_IP, LOCAL_IP)

        # 两边通信/模式检查都通过后才允许写入，避免已知错误时只动一侧。
        preflight(left_robot, LEFT_SLAVE_ID, LEFT_ACTION, "左夹爪")
        preflight(right_robot, RIGHT_SLAVE_ID, RIGHT_ACTION, "右夹爪")
        send_action(left_robot, LEFT_SLAVE_ID, LEFT_ACTION, LEFT_POSITION, LEFT_FORCE_PERCENT)
        send_action(right_robot, RIGHT_SLAVE_ID, RIGHT_ACTION, RIGHT_POSITION, RIGHT_FORCE_PERCENT)

        # 两侧开合指令连续下发，均不等待到位；有通信先后，不保证硬件同步。
        if LEFT_ACTION in ("open", "close", "move") or RIGHT_ACTION in ("open", "close", "move"):
            deadline = time.monotonic() + MONITOR_SECONDS
            while time.monotonic() < deadline:
                time.sleep(POLL_SECONDS)
                if left_robot is not None:
                    print("左夹爪：", read_state(left_robot, LEFT_SLAVE_ID), flush=True)
                if right_robot is not None:
                    print("右夹爪：", read_state(right_robot, RIGHT_SLAVE_ID), flush=True)
            print("状态观察结束，不等同于动作完成。grip=0 运动中，1 到位，2 夹住，3 掉落。")
    finally:
        failed = sys.exc_info()[0] is not None
        errors = []
        for label, robot in (("左", left_robot), ("右", right_robot)):
            if robot is not None:
                try:
                    ec = {}
                    robot.disconnectFromRobot(ec)  # SDK：释放连接，可能停止机械臂运动
                    check(ec, label + "断开连接")
                except Exception as exc:
                    errors.append(f"{label}：{exc}")
        if errors:
            print("断开失败：", errors, file=sys.stderr)
            if not failed:
                raise RuntimeError(f"断开失败：{errors}")
        # 不自动张开、重新初始化或关闭腕部电源；断开不保证停止夹爪内部动作。


if __name__ == "__main__":
    run()

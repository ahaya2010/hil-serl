# AG-160-95 双夹爪：通过 AR 腕部 RS485 控制

脚本：`dual_arm_gripper_rs485.py`。所有设置直接改文件顶部，左右机器人句柄分别为 `left_robot`、`right_robot`。已做离线验证，尚未连接现场夹爪。

## 通信关系

电脑 Python → 以太网 → 左/右 AR 控制器 → 各自腕部 xPanel RS485 → AG-160-95。

核心 SDK 指令为 `robot.XPRWModbusRTUReg(...)`。SDK 处理 Modbus 帧和 CRC，电脑不需要 USB 转 485、串口设备路径或 `pymodbus`。这里不使用 DO/DI，因而不需要填写 DO 板号。

夹爪需要腕部电源正常，控制器的串口设置与夹爪一致。厂家默认是从站地址 **1、115200 baud、8N1**，这只是默认配置，尚未确认你现场是否改过。左右夹爪各接独立总线，所以可以都使用从站地址 1。

当前本地 `xcoresdk_python-v0.7.1.ar_6` 确认有 `XPRWModbusRTUReg`，没有 `xPanelRS485Init`、`setxPanelRS485Overtime` 的 Python 绑定。脚本沿用控制器当前串口配置，不会通过一个无效的 Python 波特率变量假装配置硬件，也不切换腕部电源。串口不匹配时，需要在支持该设置的控制器界面/厂家工具中配置。

## 按顺序使用

先退出机械臂拖动、轨迹和其他 SDK 程序。独立运行脚本会建立、断开机器人 SDK 连接；**SDK 的 `disconnectFromRobot()` 会停止机器人运动**。不要将本脚本作为第二个控制会话在 RL 运动旁边直接运行。

在已安装 SDK 依赖的 `xcore` Python 环境中运行：

```bash
python /home/operator/x.shu/workspace/robot/xcore/xcore/example/dual_arm_gripper_rs485.py
```

每次修改顶部参数后重新运行。默认只读，不写夹爪寄存器。

1. **确认通信**：保持 `LEFT_ACTION = RIGHT_ACTION = "status"`。会打印初始化状态、夹持状态、实际位置和 IO 模式。暂时只测左夹爪时，将 `RIGHT_ACTION = "skip"`，该侧不会建立连接。
2. **初始化**：将需要初始化的一侧改为 `"init"`。初始化会让夹爪寻找单方向极限位置，先移除夹持物、避开夹爪行程。已初始化则跳过；正在初始化则等待。脚本不执行 `0xA5` 全行程重新标定。
3. **开合**：改为 `"open"` 或 `"close"`；左右可以不同。力值在 `LEFT_FORCE_PERCENT`、`RIGHT_FORCE_PERCENT` 修改。
4. **指定位置**：改为 `"move"`，分别修改 `LEFT_POSITION`、`RIGHT_POSITION`。

例如左侧目标 300、右侧目标 700：

```python
LEFT_ACTION = "move"
RIGHT_ACTION = "move"
LEFT_POSITION = 300
RIGHT_POSITION = 700
LEFT_FORCE_PERCENT = 20
RIGHT_FORCE_PERCENT = 20
```

位置为标定行程的 **0～1000 千分比**，0 闭合、1000 张开；不是关节角，也不是毫米。夹持力参数为 **20～100%**。AG 的直接位置控制寄存器表没有独立速度寄存器，脚本不套用其他夹爪型号的 `0x0104`；该手册说明运行速度与夹持力有关，不建议只为提速增大夹持力。

`MONITOR_SECONDS` 只控制下发后观察多久，`POLL_SECONDS` 只控制查询间隔；它们都不设置夹爪运动速度。左右目标连续下发，不等待左侧到位才发右侧，但不保证硬件同时起动。若第二侧通信失败，第一侧已经收到的指令不会自动撤销。

## SDK 指令与反馈

| 用途 | 实际调用/寄存器 |
| --- | --- |
| 连接 | 各自 `sdk.ArRobot()`、`connectToRobot(IP, LOCAL_IP)` |
| 单方向初始化 | `XPRWModbusRTUReg`，功能码 `0x06`，`0x0100 ← 1` |
| 夹持力 | 同上，`0x0101 ← 20…100` |
| 目标位置 | 同上，`0x0103 ← 0…1000` |
| 反馈 | 功能码 `0x04`，连续读 `0x0200…0x0202` |
| IO 模式 | 功能码 `0x03`，只读 `0x0402`；为 1 时拒绝位置控制 |
| 断开 | `disconnectFromRobot(ec)` |

读写缓冲使用 `sdk.PyTypeVectorInt`，类型为 `"uint16"`，CRC 不反转。每次检查 SDK 错误码，状态数据异常时不视为通信成功。

`read_state()` 返回：

```python
{
    "initialized": 1,     # 0 未初始化，1 完成，2 正在初始化
    "grip": 2,            # 0 运动中，1 到位，2 夹住物体，3 物体掉落
    "position": 350,      # 实际位置，不是目标位置
    "received_at": 123.4  # 主机 monotonic 时间，非设备采样时间
}
```

`grip=2` 时可能尚未到闭合目标，这是夹到物体的正常反馈。它不提供实际夹持力数值。写入成功只表示通信调用成功；查询可能仍读到前一动作的状态，不能把第一次 `grip=1/2` 直接认定为新动作完成。独立示例持续打印反馈，不自动宣布夹持成功，观察结束也不等于到位。

Ctrl+C 或异常时尝试断开两侧连接，不自动张开或关腕部电源。**SDK 断开不保证中止夹爪自身已接收的动作**；此示例未定义夹爪急停接口。

## 接入 RL：复用已有机器人句柄

在拥有机器人连接的进程中调用这些函数，不要同时再运行本文件的 `run()`：

```python
from dual_arm_gripper_rs485 import preflight, initialize_gripper, set_target, read_state

# left_robot/right_robot 是机器人控制程序已经连接的独立句柄。
# 任务开始前先检查模式；确需初始化时再执行，初始化本身会运动。
preflight(left_robot, 1, "init", "左夹爪")
preflight(right_robot, 1, "init", "右夹爪")
initialize_gripper(left_robot, 1)
initialize_gripper(right_robot, 1)

# 示例 action：左右分别给定位置/力百分比。只在目标变化时调用。
set_target(left_robot, 1, position=300, force_percent=20)
set_target(right_robot, 1, position=700, force_percent=20)

left_gripper_state = read_state(left_robot, 1)
right_gripper_state = read_state(right_robot, 1)
```

上述通信是同步请求，可能阻塞。不要放进 1 kHz 机械臂实时回调，也不要未经 SDK 线程安全验证就让多个线程并发调用同一句柄。应由现有连接所属程序串行处理夹爪请求，并将最近一次反馈和时间提供给 RL；是否能满足你期望的 20 Hz，需要现场测量调用耗时。独立 `run()` 只用于停机时测试夹爪。

## 不能通信时

- 控制器连接失败：核对顶部机器人 IP、电脑网卡 IP 和现有连接占用。
- 控制器能连接、Modbus 读取失败：核对腕部供电、线缆的 485 A/B、从站地址及串口参数。脚本不会自动扫描地址、修改波特率或重启硬件。
- `IO 模式=1`：夹爪目前选择了数字 IO 控制。通过夹爪配置工具关闭 IO 模式后再测试；脚本不自动改变该持久设置。
- 初始化未完成：先执行 `init`，查看反馈；未成功时不继续写目标。更换过指尖、行程标定错误属于另一项标定操作，本脚本不自动处理。

接口依据：[珞石 Python 方法文档](https://docs.rokae.com/en/docs/SDK--0-7-x-AR/python/python_method/)；寄存器及默认配置依据：[大寰 AG 系列 Modbus 手册 V2.5](https://www.dh-robotics.com/wp-content/uploads/2022/12/AG-%E7%B3%BB%E5%88%97%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C_V2.5MODBUS-%E7%89%88-.pdf)。若现场夹爪固件附带的寄存器表不同，应以匹配固件的表为准。

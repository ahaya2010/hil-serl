# 双臂清错与模式恢复

脚本：[dual_arm_recover_sdk.py](/home/operator/x.shu/workspace/robot/xcore/xcore/example/dual_arm_recover_sdk.py)。从 [dual_arm_drag_sdk.py](/home/operator/x.shu/workspace/robot/xcore/xcore/example/dual_arm_drag_sdk.py) 提取下使能、静止确认、退出残留模式和清错流程，补充运动缓存清理，以及默认关闭的实时错误恢复选项。

左右分别使用 `left_robot`、`right_robot` 和独立错误码字典；`recover()` 中直接列出 SDK 指令，`run()` 依次处理两臂。没有控制器类、命令行参数或轨迹封装。一臂报错会记录原因，然后继续尝试另一臂；Ctrl+C 则清理当前已连接的机械臂并中止后续处理。

## 运行

先结束 SpaceMouse、轨迹、拖动及其他控制程序，让机器人停止。此脚本的 SDK 连接和模式复位会影响原控制会话；它不负责终止仍在运行的旧 Python 进程。

直接修改顶部变量：

```python
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"
RECOVER_RT_ERRORS = False
```

运行一次，完成后自动退出：

```bash
/home/operator/miniconda3/envs/xcore/bin/python /home/operator/x.shu/workspace/robot/xcore/xcore/example/dual_arm_recover_sdk.py
```

运行会实际连接、下使能、清错、清空 SDK 运动缓存并切换模式。脚本不请求上使能、不启动拖动、不下发关节或末端运动目标。

## 默认逻辑与 SDK 指令

每台机械臂独立执行：

| 顺序 | SDK 指令 | 作用 |
| --- | --- | --- |
| 1 | `connectToRobot(ip, LOCAL_IP)` | 连接该臂 |
| 2 | `operationState(ec)` | 读取当前运行状态；明确为 `drag` 时先调用 `disableDrag(ec)` |
| 3 | `setPowerState(False, ec)` | 请求下使能 |
| 4 | `powerState(ec)`、`jointVel(ec)` | 确认下使能且七轴速度连续 0.3 秒接近零，默认容差 0.01 rad/s |
| 5 | `clearServoAlarm(ec)` | 尝试清除伺服报警，并检查 SDK 错误码 |
| 6 | `setMotionControlMode(sdk.MotionControlMode.Idle, ec)` | 退出残留控制模式，再查询确认 `operationState == idle` |
| 7 | `setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec)` | 选择普通 SDK 命令模式 |
| 8 | `setOperateMode(sdk.OperateMode.manual, ec)` | 切到手动模式并确认 |
| 9 | `moveReset(ec)` | 清空已发送的 SDK 运动指令及其执行信息，不调用 `moveStart()` |
| 10 | 下使能 → 静止确认 → `Idle` → `manual` | 结束时再次确认状态，默认及可选 RT 分支均执行 |
| 11 | `disconnectFromRobot(ec)` | 释放连接 |

与原拖动脚本相比，这里将 `clearServoAlarm()` 放到下使能、静止之后、等待 `idle` 之前，避免可清除的伺服报警一直阻断空闲状态确认。原脚本中的 `enableDrag()` 和拖动保持循环没有提取进来。

历史上出现的 `power=off, operation=rtControlling` 表明下使能与运动控制模式是不同状态。下使能不一定让模式自动变为 `idle`，所以需要在静止后显式切 `MotionControlMode.Idle`。`moveReset()` 清的是运动队列，不能代替这一步；`clearServoAlarm()` 清的是伺服报警，也不能代替模式切换。

## 可选实时错误恢复

默认 `RECOVER_RT_ERRORS=False`，执行上面的基础流程，不为清错额外进入实时模式。

如需调用实时控制器的错误恢复接口，改成 `True`。在清空普通运动队列之后，额外执行：

```python
robot.setOperateMode(sdk.OperateMode.automatic, ec)
robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, ec)
rt = robot.getRtMotionController()
rt.automaticErrorRecovery(ec)
```

实际脚本逐条检查错误码，并等待操作模式切换。此分支不调用 `setPowerState(True)`、`startMove()`、`startLoop()` 或 `ServoJ()`；结束后同样请求下使能，确认静止，再切回 `Idle` 和 `manual`。

`automaticErrorRecovery()` 是实时运动错误恢复接口，与 `clearServoAlarm()`、`moveReset()` 各自作用不同。参见 [官方 SDK 方法说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_method/)；关闭拖动参见 [Python SDK 方法说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/python/python_method/#disabledrag)。

## 结果与边界

成功时每臂打印“恢复流程成功；断开前确认下使能、静止、manual、idle”。这表示本次 SDK 调用及状态确认成功，结果是断开前读取的状态，不代表已消除所有硬件故障。随后由你的运动或拖动程序自行设置所需模式。

出现错误时，打印对应机械臂和失败指令，仍尝试下使能及断开；无法确认静止就不复位模式。另一臂继续单独恢复，最终任一臂失败都会抛出错误，不会打印“双臂恢复流程完成”。

急停未释放、实际关节超限、负载/安装参数不正确、传感器故障等仍需要处理原因。脚本不移动到零位，不修改关节限位、零点、负载或安装参数。

## 左臂 J5 在 +178° 上限：单轴回退后接续拖动

2026-10-28 新增同目录 `recover_left_j5_drag.py`，专门处理此次左臂 J5 在上限附近的情形。原 `dual_arm_recover_sdk.py` 继续只负责清错/模式恢复；新脚本包含真实点动，不要混淆两者。

在 `xcore/example` 目录运行：

```bash
python recover_left_j5_drag.py
```

IP 与负载取自同目录 `dual_arm_drag_payload.py`。先退出其他控制程序并在现场确认左臂 J5 负方向运动时机械臂、工具与另一臂之间的间隙。恢复阶段只连接左臂，设置其现有负载配置、保留 TCP 与参考系，在手动 NRT 模式中操作：

1. 读取实时关节角和软限位，目标取 **J5 实际上限减 15°**；对于本次上限 +178°，约为 +163°。其他关节不设运动目标。
2. 每按一次回车，调用一次轴空间 `startJog(..., rate=0.01, step<=1.0, index=4, direction=False)`。轴空间步长单位为度，编号 4 对应 J5，False 表示角度减小。满足现场手动使能条件后才会上使能运动。
3. 每步完成后调用 `stop()`、下使能并确认静止。输入 `q`、Ctrl+C 或输入流结束均中止恢复，不进入拖动。点动时不要用手拉机械臂；回车是运动命令，不是松开即停的使能开关，异常时使用现场急停。
4. J5 达到恢复余量、左臂拖动检查通过且恢复连接清理成功后，脚本自动调用原双臂负载拖动流程，并固定使用按键模式。此时两臂都会连接并配置各自负载，按各臂末端拖动键即可尝试拖动，Ctrl+C 退出。

脚本不关闭/扩大限位，也不通过 RT 清错替代位置恢复。其他关节接近限位、J5 超上限超过 0.5°、反馈异常、关节意外运动、限位被外部更改、单步超时或任何停止失败时终止流程。0.5° 是这个专用脚本的处理范围，不是机械允许超限量；15° 是恢复目标余量，不保证控制器必然接受拖动。

根据[官方超限处理说明](https://docs.rokae.com/docs/xCore/11-%E5%AE%89%E5%85%A8%E5%8A%9F%E8%83%BD/)，xCore V2.2 起的非 RSC 机器人支持超限后向限位内侧 Jog。现场固件/安全控制器如果拒绝上使能或向内 Jog，新脚本保留错误并停止，不尝试绕过；这种情况需要在示教器上按对应机型的厂家恢复流程处理。`recoverState(1)` 是急停恢复接口，不是关节超限拖动接口。

SDK 参数及每次 Jog 必须调用 `stop()` 的要求见[Python SDK 方法说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/python/python_method/#startjog)。已做离线模拟测试与语法检查，未连接实机；无法据此保证现场固件支持或判断实际运动路径无碰撞。

本次仅进行模拟 SDK 测试及语法检查，没有连接机器人。实机恢复结果以运行时返回值和状态为准。

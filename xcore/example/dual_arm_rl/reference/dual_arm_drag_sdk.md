# AR 双臂拖动：dual_arm_drag_sdk.py

这是独立的双臂拖动示例。左右使用 `left_robot`、`right_robot` 两个句柄，主要 SDK 调用按顺序写在 `run()` 中。没有 RT 回调、轨迹插补或录制功能。两臂可同时独立手动拖动，不做镜像跟随或约束两臂相对位姿。

## 本次报错的原因

旧程序 `scripts/dual_arm_drag.py` 将 `operationState == OperationState.drag` 作为唯一成功条件。你这次运行的本机日志记录：

```text
18:51:19.832 enableDrag end, rt:true (0)
18:51:24.898 disableDrag end, rt:true (0)
```

结合你提供的 `rtControlling` 状态，可确定：左臂开启拖动的 SDK 调用返回了成功，而旧程序约 5 秒后因状态判断超时而退出，尚未执行右臂的 `enableDrag()`。这不等于控制器拒绝了拖动。

本机 SDK v0.7.1.ar_6 的 `enableDrag()` 会依据当前运行状态选择普通拖动或 RT 拖动命令；RT 分支并不保证状态切成枚举 `drag`。这是依据当前 SDK 和运行日志作出的判断，不能把所有场景下的 `rtControlling` 都解释成正在拖动。

新脚本先在下使能且持续静止后退出旧 RT 模式，再进入普通命令模式；两臂的 `enableDrag()` 均返回成功后，才接受 `drag` 或 `rtControlling`，并继续监测手动模式和电源状态。启动前残留的 `rtControlling` 仍必须退出到 `idle`，退出失败就停止。

## 使用

先结束 SpaceMouse、轨迹、限位恢复及其他控制程序，并让双臂停止。拖动使用控制器当前的负载及安装参数；这些参数应与实物一致。

修改脚本顶部：

```python
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"
FREE_DRAG = False
```

- `FREE_DRAG=False`：按住各臂末端拖动键，保留旧拖动程序的设置。
- `FREE_DRAG=True`：免按键直接拖动。该值直接传给 SDK 的 `enable_drag_button` 参数；不要按参数名称反向理解。
- `POLL_SECONDS` 只是状态查询间隔，不控制拖动速度；拖动速度取决于人的操作及控制器。

运行即连接并切换实机模式，无额外命令行参数：

```bash
/home/operator/miniconda3/envs/xcore/bin/python /home/operator/x.shu/workspace/robot/xcore/xcore/example/dual_arm_drag_sdk.py
```

看到“双臂拖动指令已接受”后，按设置操作两臂。`Ctrl+C` 会分别关闭拖动、请求下使能、确认静止、切换 `Idle` 并断开。一臂清理报错不会跳过另一臂；若出现“清理未全部完成”，请依据列出的错误确认现场状态。

## SDK 调用顺序

左右各自执行以下操作；没有 `setPowerState(True)`，因为普通拖动开启前要求手动、下使能：

| SDK 调用 | 作用 |
| --- | --- |
| `connectToRobot(IP, LOCAL_IP)` | 连接该臂 |
| `operationState(ec)` | 读取运行状态，打印启动前状态 |
| `setPowerState(False, ec)` | 请求下使能 |
| `powerState(ec)`、`jointVel(ec)` | 确认下使能、速度反馈持续接近零 |
| `setMotionControlMode(sdk.MotionControlMode.Idle, ec)` | 退出旧控制模式，并等待 `idle` |
| `setMotionControlMode(sdk.MotionControlMode.NrtCommandMode, ec)` | 选择普通 SDK 命令模式 |
| `setOperateMode(sdk.OperateMode.manual, ec)` | 切换到手动模式 |
| `clearServoAlarm(ec)` | 尝试清除伺服报警；不能修复真实关节超限 |
| `enableDrag(0, 2, ec, FREE_DRAG)` | 开启轴空间自由拖动；0=轴空间，2=自由拖动 |
| `disableDrag(ec)` | 关闭本次拖动 |
| `setPowerState(False, ec)` | 退出时再次请求下使能并确认 |
| `setMotionControlMode(sdk.MotionControlMode.Idle, ec)` | 退出时清理控制模式 |
| `disconnectFromRobot(ec)` | 释放该臂连接 |

`check()` 只检查 SDK 错误码；`wait_state()`、`wait_off_still()` 只负责等待状态确认。主流程不使用统一的 arms 控制对象，仅退出清理共用两段循环，保证一臂失败时仍处理另一臂。

## 如果仍报错

- **“退出旧模式”超时**：查看是否仍有 RT 程序或 RobotAssist 控制会话占用；不要直接把这个状态当作拖动成功。
- **`enableDrag` 返回非零错误码**：这是实际的开启失败，与本次旧脚本误判不同。脚本会打印是哪一臂、哪条指令失败，并清理两臂。
- **关节超限、负载或力矩传感器报警**：先处理对应原因。本脚本不修改限位、零点、安装参数或标定参数。

方法及按钮参数参见 [珞石 Python SDK 方法说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/python/python_method/)；手动、下电的拖动前提及错误码参见 [官方错误码说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_error/)。

本次只做离线语法检查和模拟 SDK 测试，没有连接或执行实机；实机模式切换效果仍需现场验证。旧拖动脚本保留不变。

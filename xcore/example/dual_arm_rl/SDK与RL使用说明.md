# AR 双臂基本 SDK 与 RL 接入

本目录集中放置 RL、关节初始化、拖动、清错和 SpaceMouse 脚本。旧目录中的原始脚本保持原样；迁移副本改为从本目录 `sdk/` 加载库，并默认关闭实机执行。新 RL 脚本没有控制器封装类：左右句柄独立，核心运动流程直接调用 SDK；额外函数仅处理共同的准备指令、四元数、进程通信和状态接收。

## 1. 现有脚本的分工

| 文件 | 作用 | 关键 SDK |
| --- | --- | --- |
| `recover_joint.py` | RL 开始前运动到指定关节构型；目标直接填写 rad | `MoveAbsJCommand` → `moveAppend` → `moveStart` |
| `dual_arm_recover_sdk.py` | 双臂清错、退出残留模式，最后下使能 | `clearServoAlarm`、`automaticErrorRecovery`、`setMotionControlMode(Idle)` |
| `dual_arm_drag_sdk.py` | 双臂拖动开启/退出，用于人工示教 | `enableDrag`、`disableDrag` |
| `spacemouse_cartesian_rt.py` | 当前单臂 SpaceMouse 笛卡尔遥操作；输入增量积分为目标 | `setControlLoopCar` → `startMove` → `startLoop(False)` |
| `dual_arm_rl_servol.py`（新增） | 双臂 RL 绝对 TCP 目标，独立进程以 20 Hz 发送并回传 state | `setServoJoint` → `startMove(cartesianPosition)` → `sendCommand` |
| `dual_arm_human_intervention.py` | 全人工 / RL 异常时切换鼠标来源；默认纯模拟 | 复用上面的唯一 ServoL 控制进程 |
| `ar_example.py`、`base_example.py` | 查询原始 SDK 用法 | 按具体函数阅读，不建议直接执行整份示例的主入口 |

`recover_joint.py` 是关节目标运动程序；清错恢复程序是 **`dual_arm_recover_sdk.py`**。清报警不能修复实际关节越限，也不能把不可达位姿变成可达位姿。

当前 `ar_example.py` 的主入口还含软限位设置，部分示例会先运动到固定构型；其 `servoj` 示例目标只列了 6 个关节，不可直接用于 7 轴 AR。`base_example.py` 主入口包含上使能及拖动操作，并存在 `ec` 名称与左右错误码变量不一致的地方。本次没有批量改写这些参考文件。

## 2. 最少需要了解的 SDK 指令

```python
from Release.linux import xCoreSDK_python as sdk
left_robot = sdk.ArRobot()
right_robot = sdk.ArRobot()
left_ec, right_ec = {}, {}
```

同一控制器的句柄由一个控制程序持有。不要同时运行 RL、SpaceMouse、拖动或关节初始化程序。

| 功能 | 单臂调用形式 | 含义 |
| --- | --- | --- |
| 连接 | `robot.connectToRobot(robot_ip, local_ip)` | 本机有线地址与机器人地址不同 |
| 使能状态 | `robot.powerState(ec)` | `PowerState.on / off` |
| 操作模式 | `robot.operateMode(ec)` | `OperateMode.automatic / manual` |
| 运行状态 | `robot.operationState(ec)` | `idle / moving / drag / rtControlling / error ...` |
| 上下使能 | `robot.setPowerState(True/False, ec)` | 请求切换后读取 `powerState` 确认完成 |
| 手动/自动 | `robot.setOperateMode(sdk.OperateMode.manual/automatic, ec)` | 拖动准备使用手动，程序运动使用自动 |
| 运动指令模式 | `robot.setMotionControlMode(sdk.MotionControlMode.NrtCommandMode/RtCommandMode/Idle, ec)` | 普通命令 / 实时命令 / 退出控制模式 |
| 伺服清错 | `robot.clearServoAlarm(ec)` | 清除可清除的伺服报警 |
| RT 清错 | `rt.automaticErrorRecovery(ec)` | 获取 RT 控制器后恢复实时错误 |
| 普通状态读取 | `robot.jointPos(ec)`、`jointVel(ec)`、`jointTorque(ec)` | 位置 rad、速度 rad/s、关节力矩 Nm |
| 普通运动清队列 | `robot.moveReset(ec)` | 清除旧普通运动缓存，不启动运动 |
| 关节目标 | `sdk.MoveAbsJCommand(q_rad, 100., 0.)`，再设 `command.jointSpeed = 0.1` | 7 个绝对关节角；速度比例 10%；末端停下 |
| 普通轨迹下发 | `robot.moveAppend([command], sdk.PyString(), ec)` → `robot.moveStart(ec)` | 先入队，再启动 |
| 拖动 | `robot.enableDrag(0, 2, ec, free_drag)` / `robot.disableDrag(ec)` | 沿用当前拖动脚本的配置；准备时先下使能、退出旧模式 |
| 实时控制器 | `rt = robot.getRtMotionController()` | 左右臂各有自己的 rt |
| 控制器滤波 | `rt.setFilterFrequency(10., 10., 10., ec)` | 三个值分别为关节、笛卡尔、力矩滤波截止频率 |
| 停止实时运动 | `rt.stopMove()` | 先停止实时控制，再下使能 |
| 断开 | `robot.disconnectFromRobot(ec)` | 释放连接；不要用断开替代正常停止流程 |

`PowerState`、`OperateMode`、`MotionControlMode` 是不同维度。`rtControlling` 不等于机器人一定正在运动，`power=off` 也不保证运行模式已经回到 `idle`。有残留模式时先单独运行恢复程序。

## 3. 回调与 ServoL 怎么选

| | 当前 SpaceMouse 回调 | 新 RL ServoL |
| --- | --- | --- |
| 外部输入 | 鼠标数据或模型目标，可低频更新 | 模型期望 20 Hz，可短时波动 |
| 上位机运动目标生成 | SDK 名义约每 1 ms 调用 Python 回调 | 控制进程每 50 ms 处理并发送一次目标 |
| 实际入口 | 回调返回 `CartesianPosition`，SDK 自动发送 | 直接 `rt.sendCommand(CartesianPosition)` |
| 所需调度接口 | `setControlLoopCar`、`startLoop(False)` | 不用 `setControlLoopCar/startLoop/stopLoop` |
| 对主机调度的要求 | 高频回调必须及时返回 | 50 ms 周期更宽松，但仍需监测超时 |
| 当前选择 | 保留用于遥操作参考 | 你已确认控制器支持 4.0 ServoL，因此用于新 RL 示例 |

`xcoresdk_python-v0.7.1.ar_6` 是上位机 SDK 版本，不是控制器固件版本。普通 RT `sendCommand` 不能直接降频到 20 Hz：本示例先调用 `setServoJoint(0.05, LOOKAHEAD, SERVO_KP, ec)` 开启相应 Servo 模式，再用笛卡尔命令类型。接口名称虽然是 Joint，本地 `ar_example.py::servol` 也是这一调用组合。官方方法说明把 ServoL 列为 4.0 功能。[官方 Servo 方法说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_method/#setservojoint)

## 4. 新脚本的数据流与防抖逻辑

```text
RL 主进程：state → policy(state, elapsed) → 左右绝对 TCP action，期望 20 Hz
                        ↓ 容量为 1 的信箱，旧目标不积压
控制子进程：读取最新双臂目标 → 位置/四元数平滑、限速 → 50 ms 发送节拍
                        ↓ 左右分别 sendCommand()
              两台控制器执行 ServoL、内部插补及滤波

两台控制器 → 每 8 ms 的真实状态数据 → 控制进程更新 → 最多 50 Hz 回传 RL
```

只创建一个控制子进程，两臂句柄都在其中创建、使用和断开；模型主进程不连接机器人。`spawn` 防止继承已创建的 SDK 连接和模型线程。

处理周期不准分为三层：

1. **模型抖动**：推理和 SDK 发送分进程。短时间没有新 action，继续对最新目标平滑；超过 `ACTION_TIMEOUT=0.30 s` 停止双臂。新目标覆盖旧目标，不积压一串迟到命令。
2. **目标不平滑**：位置使用一阶平滑和每帧增量限制；四元数使用最短弧 SLERP 平滑并限制旋转增量。控制器另设置 `FILTER_HZ=10 Hz`。这是平滑与限速，不是严格的加速度/加加速度约束规划，且会增加跟踪滞后。
3. **发送进程抖动**：采用单调时钟，从实际发送时刻安排下一帧，不使用“发送耗时再加固定 sleep”的累积误差方式；小幅迟到只发送当前帧，不压缩间隔补帧。发送前或 SDK 调用后的迟到超过 `MAX_SEND_LATE=10 ms`，结束双臂控制。

`LOOKAHEAD=0.10 s` 是 Servo 的前瞻参数，用来降低偶发间隔波动对指令处理的影响；它不是装有未来 100 ms 轨迹的缓存，也不是可以随意断流 100 ms 的承诺。更大值可能增加滞后，必须结合跟踪误差调节。`setFilterFrequency` 设置的是滤波截止频率，不会让 Python 自动定时发送。[官方前瞻与滤波说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_method/)

独立进程不能提供硬实时保证。若 SDK 单次发送阻塞 400 ms，只能在调用返回后发现并执行停止；不能用加大前瞻掩盖它。持续出现发送超期时，需要检查控制器/网络/SDK调用，并考虑实时系统或厂商支持的实时发送端。

**双臂同步含义**：同一条 action 同时提供两臂目标，控制进程同一轮连续发送左右两条命令。`pair_ms` 记录两个 SDK 调用起始时刻之差。这不是硬件同步到达或刚性闭链约束；控制器实际接收/执行时差还受网络与内部调度影响。

## 5. action 与 state 接口

```python
left_action  = [x, y, z, w, qx, qy, qz]
right_action = [x, y, z, w, qx, qy, qz]
```

两组都是 **TCP 相对各自机器人基坐标系的绝对位姿**，位置单位 m、四元数顺序 wxyz。模型输出若为 xyzw，需要重排；若为世界坐标，需先按左右真实安装标定分别转换。这里不自动套用 SpaceMouse 的方向修正，也不把零数组当作合法起点。

脚本把四元数规范化，再转成 `CartesianPosition.pos` 的行优先 16 元素矩阵。TCP 沿用各臂当前工具组，臂角/构型等字段沿用起始反馈。本例不让 RL 改变冗余臂角，不改变控制器软限位。

`policy(state, elapsed)` 中可访问：

| 字段 | 内容 |
| --- | --- |
| `state['left']['q']` / `state['right']['q']` | 实测 7 关节角，rad |
| `...['dq']` | 实测 7 关节速度，rad/s |
| `...['tau']` | 实测 7 关节力矩，Nm；不是末端六维外力 |
| `...['tcp_pose']` | 实测 TCP，xyz + wxyz，各自基坐标 |
| `...['tcp_matrix']` | 同一实测 TCP 的 16 元素矩阵 |
| `...['received_at']` | 主机排空本轮接收缓存后的单调时钟时间；不是控制器采样时间 |
| `...['sample']` | 本程序成功更新的状态次数，不是控制器帧号 |
| `state['initial']['left/right']` | 本次启动时记录的 TCP，默认保持目标 |
| `state['command']['left/right']` | 最近已发送的平滑目标；用于接管参考，不是实测反馈 |
| `state['timing']` | 最近目标序号、两臂发送时刻、实际周期、发送迟到及双臂调用间隔 |

左右反馈不是硬件同步采样，时间戳分别保存。接收循环只在 `updateRobotState` 收到新帧后刷新时间；字段缺失、反馈长期中断或明显积压都会退出，不用旧缓存伪装当前 state。`sent_seq` 表示发送使用的 action 序号，**不代表到位确认**。

## 6. 使用与接入轨迹

1. 用 `recover_joint.py` 将左右臂运动到各自 RL 初始关节构型，结束该程序。需要异常恢复时运行 `dual_arm_recover_sdk.py`；需要人工拖动时运行 `dual_arm_drag_sdk.py`，结束后再进入 RL。
2. 修改 `dual_arm_rl_servol.py` 顶部 IP、速度上限、时长及滤波参数。初次保留默认 `policy()`，它只保持启动 TCP。
3. 准备实机验证时将 `RUN_ROBOT=True`，然后在 xcore Python 环境运行：

```bash
# 进入迁移文件夹后执行
python dual_arm_rl_servol.py
```

默认执行 10 秒后停止；Ctrl+C 同样请求两臂停止、下使能、退出模式并断开。启动时两臂须处于 idle 且静止，脚本不会主动接管其他轨迹/拖动会话。

左右目标在 **`policy()` 的 `left_action` 与 `right_action`** 中分别修改。真实模型只需替换这两行计算，并返回两组 7 维目标；不要在模型进程调用 SDK。

已有左右各一份 `(N, 7)` 的绝对 TCP 序列，可以在模型进程启动时一次加载文件，再将 `policy()` 改为：

```python
def policy(state, elapsed):
    k = int(elapsed * MODEL_HZ)
    left_action = left_sequence[min(k, len(left_sequence) - 1)]
    right_action = right_sequence[min(k, len(right_sequence) - 1)]
    return left_action, right_action
```

不要在每次 policy 调用中加载文件。模型每次返回未来一段 action chunk 时，由模型侧按轨迹时间挑选当前应执行的那一点、每约 50 ms 发布一对目标；新 chunk 替换未执行的未来计划。本示例的信箱不是整段轨迹队列，不应一次高速塞入全部 N 个点。

由于使用最新目标和平滑跟踪，以上是连续在线跟随，**不保证经过每个输入点或在指定时刻到达**。最后一点需要足够保持时间；`RUN_SECONDS` 到时会直接结束控制。严格按时执行整段 chunk 需要另加带时间戳的缓存和轨迹重定时。

## 7. 参数调整与离线验证

- `MODEL_HZ`：模型期望输出频率；改它不会自动改机器人发送频率。
- `SEND_HZ`：控制进程发送频率；同时用于 SDK 的 Servo 周期配置。
- `MAX_LINEAR_SPEED`、`MAX_ANGULAR_SPEED`：位置/姿态目标每秒最大变化量；不是控制器所有关节速度的保证。
- `SMOOTH_SECONDS`：越大越柔和、延迟越大；`FILTER_HZ` 越低通常滤波越强。
- `MODEL_JITTER_SECONDS=0.01`：模型进程模拟约 40–60 ms 的输出节拍，观察 `left_period_ms/right_period_ms` 是否仍约 50 ms。还应查看 `late_ms`、`pair_ms`，不能只看运动是否平滑。
- `MAX_TRANSLATION/MAX_ROTATION`：本次起点附近的目标范围，不能替代碰撞、奇异位形、关节可达性判断。

测试文件：`tests/test_dual_arm_rl_servol.py`。模拟 SDK 验证双臂独立目标、首帧保持、抖动输入、发送超时、陈旧 action/state、四元数及异常清理。测试不会创建真实机器人句柄。本次未执行任何实机控制，离线通过不代表控制器的实时性能已验证。

具体目标设置、模型接入代码及全人工/半人工验证流程，见 `使用示例与人工接管.md`。人工接管的纯逻辑测试在 `tests/test_human_intervention.py`。

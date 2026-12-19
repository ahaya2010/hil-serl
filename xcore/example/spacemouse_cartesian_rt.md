# SpaceMouse 末端位姿遥操作（四元数）

脚本：[spacemouse_cartesian_rt.py](spacemouse_cartesian_rt.py)。沿用 `spacemouse_joint_rt.py` 的单臂控制方式，退出流程已单独修复，当前选择左臂 `ROKAE_HOST_UNSET`，右臂为 `ROKAE_HOST_UNSET`，本机 `ROKAE_HOST_UNSET`。原关节脚本不变。

鼠标 `x/y/z` 控制末端 TCP 平移，`roll/pitch/yaw` 控制绕 X/Y/Z 的旋转速度；姿态在 Python 中用单位四元数 **`[w, x, y, z]`** 保存。无需按键，回中保持最后下发的目标，Ctrl+C 停止实时控制、下使能、断开并关闭鼠标。

鼠标和默认世界方向统一约定为 **X 向前（远离操作者）、Y 向左、Z 向上**。输入使用 `pyspacemouse.AxisConvention.ROS`，这里只使用坐标约定，无需安装或运行 ROS。旋转三个通道分别绕这些轴，正方向遵循右手定则。

## 如何使用

顶部直接修改 IP、方向、速度；没有命令行参数。运行前退出关节遥操作、拖动、轨迹及其他控制程序。机器人应静止，现有 TCP/工具负载配置应与实物相符。

```python
ROBOT_IP = "ROKAE_HOST_UNSET"  # 右臂改为 ROKAE_HOST_UNSET
CONTROL_FRAME = "world"    # "world"、"base" 或 "tool"
BASE_RPY_OVERRIDE_DEG = {"ROKAE_HOST_UNSET": (-90., 0., 0.)}
LINEAR_DIRECTION = (1, 1, 1)
ANGULAR_DIRECTION = (1, 1, 1)
MAX_LINEAR_SPEED_M_S = (0.1, 0.1, 0.1)
MAX_ANGULAR_SPEED_DEG_S = (20., 20., 20.)
```

```bash
/home/operator/miniconda3/envs/xcore/bin/python /home/operator/x.shu/workspace/robot/xcore/xcore/example/spacemouse_cartesian_rt.py
```

`CONTROL_ROBOT=True` 表示运行就连接实机并上使能；`False` 直接退出。新脚本不自动回零或移动到预设起点，从启动时的实际 TCP 位姿开始。

| 参数 | 含义 |
| --- | --- |
| `MAX_LINEAR_SPEED_M_S` | 所选控制坐标系各轴最大平移速度；当前 `0.1` 为 100 mm/s，多轴同时输入时合速度可更大 |
| `MAX_ANGULAR_SPEED_DEG_S` | 各轴最大角速度；内部转成 rad/s，多轴同时输入时合角速度可更大 |
| `LINEAR_DIRECTION`、`ANGULAR_DIRECTION` | 三个通道各自的方向；对应位置改成 `-1` 可反向 |
| `CONTROL_FRAME="world"` | 默认。输入按世界 X 前/Y 左/Z 上解释，结合 `baseFrame()` 和下方左臂修正，把速度转到机器人基坐标 |
| `BASE_RPY_OVERRIDE_DEG` | 按 IP 设置本脚本使用的基坐标相对世界的姿态（度）。左臂按实测用 `(-90,0,0)`；字典中没有的 IP 沿用 SDK 配置 |
| `CONTROL_FRAME="base"` | 平移和旋转增量沿机器人基坐标轴；侧装机器人的基坐标轴不一定与桌面一致 |
| `CONTROL_FRAME="tool"` | 增量沿当前目标 TCP 的局部坐标轴 |
| `DEADZONE=0.08` | 去除鼠标回中噪声，剩余区间重新缩放至 0～1 |
| `FILTER_HZ=10` | 控制器指令滤波截止频率；不是鼠标采样频率或发送频率 |
| `MAX_TRANSLATION_M=0.15` | 本次启动位置周围允许的目标位移半径，超过后结束运动 |
| `MAX_ROTATION_DEG=45` | 相对启动姿态的最大目标旋转角，超过后结束运动 |
| `INPUT_TIMEOUT=0.25` | 非零输入超过 0.25 秒没有新轴数据包则结束运动 |
| `MAX_CALLBACK_GAP=0.02` | 相邻回调间隔超过 20 ms 则结束，不累计时间追赶 |

本脚本由控制器完成笛卡尔运动的关节求解，**七个关节都可能运动，J1～J4 不再固定**。设置的目标范围不能替代避障，另一个机械臂、桌面和工具都需要纳入运动空间考虑。

## 世界方向与左右臂基坐标

`world` 模式在连接时读取一次 `robot.baseFrame(ec)`，得到基坐标相对世界的旋转。若当前 IP 在 `BASE_RPY_OVERRIDE_DEG` 中，用该值替代读取到的姿态，得到本脚本使用的 `R_world_base`。每帧先按鼠标/世界各轴计算速度，再用逆旋转转换：

```python
v_base = R_world_base.T @ v_world
omega_base = R_world_base.T @ omega_world
```

随后在基坐标中积分位置和四元数，发送的 `CartesianPosition.pos` 始终是基坐标下的目标。读取及转换都在上位机完成，不调用 `setBaseFrame()`，不更改控制器安装设置。`baseFrame()` 在启动时读取，不在实时回调中查询。

左臂控制器报告全零，但你实测“前推→前、右推→上、上提→左”。由此推得左臂基坐标相对期望世界为 `Rx=-90°`，需要把世界 `(x,y,z)` 转成基坐标 `(x,-z,y)`。此处替代的是安装姿态，不是再叠加一次旋转；若将来控制器安装参数已经修正，可删除字典中的左臂条目，直接采用 SDK 返回值。

右臂仍使用已验证正确的 SDK `Rx=+π/2`。修正后的世界模式对应关系为：

| 鼠标动作 / 世界方向 | 左臂基坐标增量 | 右臂基坐标增量 |
| --- | --- | --- |
| 向前 / +X | +X | +X |
| 向左 / +Y | +Z | −Z |
| 向上 / +Z | −Y | +Y |

角速度采用相同轴映射，在转换后生成增量四元数。切换左右臂只需修改 `ROBOT_IP`，程序会按 IP 选择修正；不要再手工交换 `_mouse_motion()` 的轴，否则会重复转换。启动日志同时显示 SDK 返回值与本脚本实际使用的姿态，便于核对。

以上按约定把控制器世界方向视为前/左/上，实际方向取决于其安装配置是否与现场一致。这不是双臂空间标定。这里控制相对位姿增量，因此只用安装旋转；两臂绝对目标协作仍需共同世界坐标及真实底座位置。

选择 `base` 时，鼠标前/左/上直接对应所选臂基坐标 X/Y/Z；选择 `tool` 时，直接对应当前目标 TCP 的 X/Y/Z。这两种模式不做世界到基坐标的转换。

## 鼠标如何变成四元数和运动指令

```text
SpaceMouse 六轴数据（X 前、Y 左、Z 上）
  → 主线程读取 USB，真实轴包更新输入缓存及时间戳
  → SDK 笛卡尔实时回调读取缓存
  → 死区处理、方向调整、速度缩放
  → world 模式：平移速度和角速度从世界坐标旋转到基坐标
  → 平移速度积分 + 旋转增量四元数累乘、归一化
  → 位置与四元数合成为 4×4 齐次矩阵
  → CartesianPosition.pos
  → SDK 自动下发 → 控制器滤波、笛卡尔运动执行
```

鼠标给出的旋转分量是归一化操纵量。代码将其映射成角速度 `ω`，每个名义 1 ms 周期计算旋转向量 `r = ω × DT`，令 `θ = ||r||`：

```python
delta_q = [cos(theta/2), sin(theta/2) * r_x/theta,
           sin(theta/2) * r_y/theta, sin(theta/2) * r_z/theta]
```

零角度采用连续的小角度极限。`world` 模式先转换成基坐标角速度，再与 `base` 模式一样使用 `q_new = delta_q ⊗ q`；TCP 局部增量使用 `q_new = q ⊗ delta_q`。每帧归一化，避免累积数值误差。纯旋转保持 TCP 位置不变，绕 TCP 自身旋转；不会把整个位置向量绕基座原点旋转。

例如绕 Z 的满量程输入、速度设为 10°/s，每个周期的目标旋转增量为 0.01°。鼠标回中后不再积分，继续返回最后的目标矩阵；由于控制器滤波和实际跟随存在延迟，实机可能再短暂跟随后稳定。

## 珞石 SDK 实际接收什么

当前版本没有可直接填写的 `CartesianPosition.quaternion` 字段。内部使用四元数，发送边界转换为 `CartesianPosition.pos`：**行优先、16 个元素的 4×4 矩阵**，平移在索引 3、7、11，单位米。参见[官方 Python 数据结构](https://docs.rokae.com/docs/SDK--0-7-x-AR/python/python_data/)。

核心 SDK 调用直接写在脚本中：

```python
robot.setOperateMode(sdk.OperateMode.automatic, ec)
robot.setMotionControlMode(sdk.MotionControlMode.RtCommandMode, ec)
rt = robot.getRtMotionController()
robot.clearServoAlarm(ec)
rt.automaticErrorRecovery(ec)
rt.setFilterFrequency(FILTER_HZ, FILTER_HZ, FILTER_HZ, ec)
rt.setEndEffectorFrame(tcp_matrix, ec)
robot.setPowerState(True, ec)

rt.setControlLoopCar(callback)
rt.startMove(sdk.RtControllerMode.cartesianPosition)
rt.startLoop(False)
```

回调返回 `sdk.CartesianPosition` 对象，SDK 负责发送，不另外调用 `sendCommand()`。`startLoop(False)` 是后台持续运行，主线程负责读鼠标。名义规划周期为 1 ms；普通 Python/Linux 不保证严格实时，回调中不读 USB、不查询机器人、不打印、不休眠。SDK 的回调限制参见[AR 机型说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/实时模式常见问题/cpp_rt_ar_special/)。

SDK 自带 `eulerToQuaternion()` 在本机版本中返回 `[w,x,y,z]`，脚本只在初始化时使用，已用本机数据对象离线核对。实时旋转计算不经过欧拉角，也不需要安装 SciPy。

## TCP 和首帧

1. 读取 `robot.toolset(ec).end`，取得当前 SDK 工具组中 TCP 相对法兰的位姿，并用 `rt.setEndEffectorFrame()` 同步到 RT 控制器。
2. 用 `cartPosture(flangeInBase)` 读取实际法兰位姿。`trans/rpy` 与 `pos` 是独立字段，通过 `utility.postureToTransArray()` 明确转换，避免把默认全零 `pos` 当成当前姿态。
3. 计算 `T_base_tcp = T_base_flange × T_flange_tcp`，从这个实际 TCP 起点初始化位置和四元数；首帧原样返回该矩阵。
4. 保留读取到的 `elbow`、`hasElbow`、轴配置和外部轴信息。若控制器提供有效臂角则沿用起始臂角，不人为设置成零。

没有工具偏移时 TCP 即法兰。此处沿用 SDK 当前工具组，不假设 RobotAssist 显示的外部工件坐标就是机器人基坐标。`setEndEffectorFrame()` 会设置实时 TCP 配置，其作用及保存规则参见[官方方法说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/cpp_method/)。

## 退出和验证范围

输入失效、回调长时间中断、目标超出本次范围或控制器报警时，程序结束实时运动并进入清理；Ctrl+C 使用相同流程：

1. 令 `running=False`，最多等待 0.5 秒，让实时回调生成 `setFinished()` 结束帧。等待释放 Python GIL，避免主线程立即进入 native 停止接口，与尚需 GIL 的回调互相等待。
2. 调用 `stopMove()`，随后下使能并查询确认 `PowerState.off`。
3. 调用 `stopLoop()`，再切换 Idle、断开机器人并关闭鼠标。

结束帧事件仅表示 Python 已生成结束帧，不是控制器停止确认。回调已经停止时，等待超时仍继续执行清理。每一步开始前立即输出日志；某一步抛出异常仍尝试后续操作，最后汇总错误。报警分支也统一走此流程，不提前调用 `stopLoop()`。

2026-10-28 的 SDK 日志中，PID 1341321 和 1342023 最后均停在 `exec stopLoop`，未执行本进程的下使能；旧代码将下使能排在该调用之后。此次调整提前确认下使能，并为回调退出留出时间，但不能为 SDK native 调用提供硬超时。若仍卡住，保留最后一条 `退出：…` 日志；只有出现“已确认下使能”才表示本次清理确认了断电状态，“退出清理完成”表示全部步骤返回成功。暂停状态（`ps` 显示 `T`，例如 Ctrl+Z 后）的旧进程没有退出，也不会加载修改后的代码；应先现场确认机器人停止和下使能，再处理旧会话。急停、关节超限或奇异位形等问题仍需处理其实际原因，清错不能代替恢复。

本次没有连接机器人或打开鼠标。33 项数学、SDK 数据对象及模拟控制流程的离线测试通过，包含 Ctrl+C 清理、结束帧等待、报警路径及清理失败后的资源释放；实机退出行为、可达性、方向与时序仍需现场验证。运行离线测试：`python -m unittest discover -s xcore/tests -p test_spacemouse_cartesian_rt.py`（在仓库根目录、已安装 SDK 依赖的环境中）。

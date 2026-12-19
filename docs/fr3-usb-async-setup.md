# FR3 原生异步接口、SpaceMouse 与双相机采集

更新：2026-10-14。适用本机 Ubuntu 24.04、FR3、Franka Hand、D405、ZED Mini、双按钮 SpaceMouse Wireless。本文区分已完成的只读实测与尚未验收的运动功能；完整任务计划见 [单臂 USB 计划](fr3-single-arm-usb-plan-1014.md)。

## 直接启动低速鼠标试用

按 [简明操作指南](fr3-spacemouse-quickstart.md) 执行 `bash scripts/fr3_teleop.sh`。用户确认扩大净空后，本地配置为平移 5 mm/s、旋转 0.005 rad/s、20 mm / 3° 范围，原始 K 外力保护仍为 5 N / 1 Nm；无需用户修改 JSON 开关。下文旧 `fr3_usb_acquisition.json` / `fr3_usb_limits.json` 仍是诊断/任务草稿，启动器使用 `fr3_usb_free_space_*` 本地配置。

## 当前结论

- 最新六轴试跑仍触发软件力矩保护，尚未验收；安装角度实时回读与左臂文件一致，负载仅粗略修改总质量、重心/惯量未标定，且用户报告可能有线缆拖拽。详见文末新证据。
- 用户从 Desk 确认 System Image **5.9.2**；实际 FCI 只读连接成功，返回协议版本 **10**。协议版本不是完整 System Image 版本。
- 使用官方 **libfranka / pylibfranka 0.20.5**，项目内隔离安装；原有系统级库缺失，未覆盖其他环境。已确认异步 API 存在，后端编译通过。
- 该组合符合官方原生异步接口的版本条件。后端使用 `startAsyncJointPositionControl`、关节阻抗模式与 `RealtimeConfig::kIgnore`，直接读取实测状态；Python 每 50 ms 更新一次六维输入，经微分 IK 转为关节目标。这条路线没有主机端 1 kHz 控制回调，普通 Linux 可以进行当前采集和接口评估。
- **原生异步零输入启动、20 Hz 回执和正常退出已实测；鼠标各方向实际运动、停止距离和插入顺应性仍待验证**。不能从库/API 存在或只读采集通过推断运动验收完成，也不能直接套用原 HIL-SERL 笛卡尔阻抗控制的接触行为。

官方依据：[FR3 兼容矩阵](https://franka.de/fr3-compatibility-matrix)、[FR3 v5.9 异步接口说明](https://franka.de/franka-research-3)、[libfranka 0.20.5 异步示例](https://github.com/frankarobotics/libfranka/blob/0.20.5/examples/async_position_control.cpp)。传统外部 1 kHz FCI 路线仍适用其 [实时系统要求](https://frankarobotics.github.io/docs/doc/libfranka/docs/system_requirements.html)。

## 驱动与权限实测

| 设备 | 本次处理 | 实测结果 |
| --- | --- | --- |
| D405 | 使用 hilserl 中 pyrealsense2 2.58.4.10922；修复 USB 访问权限 | RGB + 对齐深度 640×480 @ 30 FPS；单机 60 帧约 30.22 FPS，双机联合采集正常 |
| ZED Mini | 安装官方 ZED SDK 5.5.0 核心和匹配 Python 3.10 接口；修复视频/HID 权限 | HD720 @ 30 FPS，单机 60 帧实测 30.0035 FPS，真实 RGB 图像正常，设备专属标定文件下载成功；本任务使用 `DEPTH_MODE.NONE` |
| SpaceMouse Wireless | 复用 HIL-SERL HID 解析器，补充新型号与 Universal Receiver 接入 | 六轴均收到非零输入，两个按钮按下/松开正常，实际监听收到 500 次更新 |

ZED 最初只有 12 Mbps HID、没有视频接口；用户重插后恢复 5000 Mbps USB 3 视频接口，随后补齐 HID 权限。这不是只安装 Python 包就能解决的问题。当前相机内核 UVC 接口和 SDK 均已验证。没有升级相机固件、GPU 驱动或安装用于 AI 深度的 TensorRT。SDK 官方 Linux 说明见 [Stereolabs](https://docs.stereolabs.com/docs/development/zed-sdk/linux)。

运行库位置：

- `runs/fr3_usb_insert/libfranka-root`、`deps-root`：官方库和所需开发依赖的隔离解包目录。
- `runs/fr3_usb_insert/vendor`：pylibfranka 0.20.5、pyzed 5.5 的项目内 Python 安装。
- `$HOME/.local/opt/zed-5.5`：ZED SDK 核心、资源、头文件、标定文件。`ZED_DIR` 可覆盖位置。
- `scripts/fr3_usb_python.sh`：统一设置本进程 `PYTHONPATH` / `LD_LIBRARY_PATH` / `ZED_DIR`，默认使用 `$HOME/miniforge3/envs/hilserl/bin/python`；可用 `FR3_PYTHON` 覆盖。其他普通终端 Python 不会自动找到这些隔离库。

用户已执行以下命令，安装 `/etc/udev/rules.d/70-fr3-usb-access.rules` 并授权当前设备。规则仅匹配 D405、ZED Mini、新型号 SpaceMouse 与接收器的设备 ID，不开放其他 HID。后续规则使用本机活动桌面会话的 `uaccess`；SSH 用户不自动获得同样权限，插拔后自动授权还未重新插拔验收。

```bash
sudo /usr/bin/python3 /home/operator/Workspace/vla/hil-serl/scripts/fr3_usb_permissions.py --user "$USER" --install-rules
```

以上库、标定和采集目录都不进入 Git；迁移或清理 `runs/` 前要另行备份运行依赖，不能只复制仓库源码就期待运行。

## 可直接运行的只读命令

在仓库根目录运行。`FR3_ROBOT_HOST` 应从本机部署配置设置，不写入源码。输出目录必须是新目录。

```bash
cd /home/operator/Workspace/vla/hil-serl
read -r -p 'FR3 主机地址: ' FR3_ROBOT_HOST
export FR3_ROBOT_HOST

# 核查版本和 FCI 实测状态；不启动控制、不恢复错误。
scripts/fr3_usb_python.sh scripts/fr3_usb_preflight.py \
  --system-image 5.9.2 --library-dir runs/fr3_usb_insert/vendor

# 双相机、鼠标与机器人状态；不发运动命令。
scripts/fr3_usb_python.sh scripts/record_fr3_usb.py \
  --config configs/local/fr3_usb_acquisition.json \
  --output runs/fr3_usb_insert/monitor-new-001 --seconds 10

# 检查已落盘的数据，无设备访问。
scripts/fr3_usb_python.sh scripts/summarize_fr3_usb.py \
  runs/fr3_usb_insert/monitor-new-001
```

当前本地采集配置里的 TCP=EE、力偏置=0 是**诊断占位**；本次姿态复查后夹爪宽度已更新为只读测得的 0.0793477 m，`calibration_status=diagnostic_EE_only_not_task_TCP`。原始实测状态可以用于诊断；这不是真实插头 TCP 或经过标定的接触力，不能导出为示范。夹爪宽度目前来自固定配置，尚未持续读取夹爪状态。两路相机序列号已写入忽略的本地配置，模板中保留空值。

两个相机独立线程采集，原生后端约 100 Hz 发布实测状态，20 Hz 线程选择缓存、处理输入并送入有界写盘队列。读取时不等下一帧；写盘变慢、相机过期、状态中断均终止本次采集，保留已完成的步骤。

## 已保存的实测证据

| 联合采集 | 时长/步数 | 实际频率 | 漏周期/重复相机帧 |
| --- | --- | --- | --- |
| `dual-monitor-02`：双相机 + 机器人 + 鼠标监听 | 10 秒 / 200 | 20.0003 Hz | 0 / 两路均 0 |
| `dual-monitor-03`：双相机 + 机器人，鼠标另行输入测试 | 15 秒 / 300 | 19.9968 Hz | 0 / 两路均 0 |

第二轮的时间统计（毫秒）：

| 指标 | P50 | P95 | 最大值 |
| --- | ---: | ---: | ---: |
| 决策时机器人状态帧龄 | 5.98 | 11.38 | 16.28 |
| D405 图像接收帧龄 | 19.77 | 38.66 | 39.05 |
| ZED 图像接收帧龄 | 22.30 | 33.83 | 34.50 |
| 两路图像接收时间差 | 5.18 | 27.76 | 29.79 |
| 20 Hz 周期迟到 | 0.19 | 3.75 | 5.00 |

记录位于 `runs/fr3_usb_insert/dual-monitor-02/`、`dual-monitor-03/`，各自有 `timing-summary.json`。鼠标实测为 `runs/fr3_usb_insert/mouse-input-check-02.json`。修复权限后的 ZED 单机实测为 `runs/fr3_usb_insert/zed-30hz-after-permissions.json`。这些短时、静止、无训练负载的测量不替代运动或长时稳定性验收。

## 时间对齐与数据含义

1. 同机 Python `monotonic_ns` 与 C++ `steady_clock` 使用 Linux 单调时间。每个相机帧保存接收时间、设备时间和时钟域；FR3 保存机器人时间及原生进程读到状态的时间。各设备时间保留原值，不直接互相相减。
2. 每 50 ms 决策只使用已经收到的数据。选择最新机器人状态，以及接收时间不晚于该状态的最新相机帧，保证每帧有前后两条已收到的状态可用于插值。不会用决策之后的状态或图像补齐在线观测。
3. 每台相机分别保存前后实测状态、插值比例、关节/外力线性插值，以及位置线性、旋转 SLERP 的位姿插值。插值参考是**图像软件接收时刻**。训练 `state` 仍取决策前最新状态，相机时刻的状态保存在审计元数据中，二者明确区分。
4. 默认拒绝状态超过 25 ms、图像超过 80 ms、两路接收时间差超过 40 ms、状态插值间隔超过 30 ms 的步骤。重复帧若未过期可保留，但记录 `repeated`。这些是本次工程门槛，不是官方精度保证。
5. 当前 `exposure_synchronized=false`。尚未标定相机曝光到主机接收的延迟，也没有跨设备曝光同步/时钟漂移拟合。5 mm/s 下仅 40 ms 时间差就对应约 0.2 mm 位移；正式接触采集前需用运动目标检查曝光延迟预算。`rs.align` 只做深度与颜色的空间对齐。

每回合包含 `session.json`、逐步 `step-000000.npz` 等、正常结束或中断原因 `episode.json` 和后端日志。每个 NPZ 无 pickle/object 数组，先写临时文件、fsync 后原子替换；中途退出时可恢复已完成的步骤。记录以下内容：

- 19 维状态及 `(1,128,128,3)` RGB `wrist_1` / `side_policy` / `side_classifier`；两个侧视裁剪来自同一 ZED 帧。
- 默认保留该步选中的 D405 原始 RGB/对齐深度、ZED 左目 RGB，以及设备时间和深度比例。不是所有 30 FPS 图像与所有约 100 Hz 状态的完整连续录像；未被选中的样本会从有界缓存淘汰。
- 原始鼠标动作、门控后动作、发送序号和时间、后端接受回执、实际关节目标，以及 `effective_action`（`J·Δq` 的局部投影，仅诊断）。回执表示 libfranka 写入返回，不是机器人已经完成位移。
- 采集/限幅配置、源码 SHA256、固定夹爪宽度的来源说明、终止原因。

`save_raw=true` 的本次双相机记录约 **90 MB/s，5.4 GB/分钟**。短时诊断可保留原图，长采集要预留磁盘或在确认裁剪后使用 `save_raw=false`；保留原图有利于检查接触细节。写盘队列最多 8 步，磁盘少于 2 GB 会中止。

## 实际控臂前尚需完成

初次读取的第 1 关节距机械上限约 0.13°，被 0.02 rad 内侧余量要求挡住。用户现已调整姿态；只读复查第 1 关节为 1.39240 rad，最近限位余量 86.42°，七个关节中最小余量为 60.54°，**此前关节限位问题已解除**。后端不会自动回零、清除错误或复位。

用户已报告姿态调整完成，并确认没有夹持物、配置重量包含 Hand、支架和两台相机。读回 `m_ee≈1.05 kg / m_load=0`、Idle、无错误、夹爪未抓取。3 秒静态检查共 294 个样本，位置读数相对起点最大变化 0.0082 mm，K 系估计外力最大 1.23 N、力矩最大 0.469 N·m。重心仍为 `[-0.01,0,0.03] m`，惯量仍为原配置；本轮没有独立重做完整负载标定，也没有发出运动命令。报告位于 `runs/fr3_usb_insert/pose-recheck-1791980959069144935.json` 与 `pose-recheck-static.json`。

当前姿态下首次双相机启动因 ZED 时间戳重复/回退或时钟重置检查而中止（0 步、没有运动）；30 帧单机复查未复现，再次联合采集成功保存 100 步，约 20 Hz，见 `pose-recheck-monitor-02/`。首次异常原因尚未确定，保留严格检查并增加前后时间戳诊断，不能称其已根治。本轮同时修复了运动分支合并请求/回执时重复发送时间字段导致的 Python 异常，新增回归测试。

准备两个本地配置：

- `configs/local/fr3_usb_acquisition.json`：实测 TCP、力偏置、固定夹爪宽度和裁剪；空中测试可明确选择 EE 为测试 TCP，标为 `reviewed_free_space`。真实插拔需插头 TCP，标为 `reviewed_task`。
- `configs/local/fr3_usb_limits.json`：核对实际负载/坐标、当前起点的局部工作空间、关节余量、力/力矩阈值后才改 `reviewed=true`。模板中的 `null` 必须填入实测/评审值，不能仅为了通过检查改开关。

后端当前采用平移速度上限 5 mm/s、旋转 0.05 rad/s 的模板值；输入的平移和旋转向量分别限制范数。最大局部位移半径模板为 1 cm；短目标、关节步长、跟随误差和估计外力同时检查。独立线程监测命令 150 ms/状态 100 ms 过期并请求 `robot.stop()`。这些软件限幅与超时检查已离线测试，但不是安全认证功能；主机挂起/网络失效下的停止效果还需现场验证。

在上述检查完成后，运动入口如下。**不要使用当前未评审的配置直接执行。**

```bash
scripts/fr3_usb_python.sh scripts/record_fr3_usb.py \
  --config configs/local/fr3_usb_acquisition.json \
  --limits configs/local/fr3_usb_limits.json \
  --output runs/fr3_usb_insert/teleop-new-001 --seconds 10 --execute
```

- 先操作并松开按钮，建立真实输入后的释放状态；按住配置的运动键才接受六轴动作，松开保持。按用户更正后的识别，按钮 0（左键）用于运动；按钮 1（右键）用于结束本次运行；`Ctrl-C` 中止并保留诊断。轴数据超过 150 ms 不允许沿用非零输入。
- 首轮只验证一个方向的极小输入，再依次检查六轴正负方向、松手、按钮停止、输入断流。SpaceMouse 轴遵循现有 HIL-SERL 映射，尚未通过机器人实际运动确认方向。
- 到时正常结束会额外保存最后一个动作之后的观察，并要求后端正常退出；中断记录不能直接导出训练示范。当前没有自动退出/任务复位，也没有打开夹爪的动作。

只有经过人工核对终局、完整正常结束的实际运动回合可以导出：

```bash
scripts/fr3_usb_python.sh scripts/export_fr3_usb.py \
  runs/fr3_usb_insert/teleop-new-001 \
  --outcome success --output runs/fr3_usb_insert/dataset/demo-001.pkl
```

导出为 HIL-SERL `observations/actions/next_observations/rewards/dones/masks`，成功只在最后一步给 1；`--outcome failure` 用于已确认任务终止的失败，不把单纯时限截断自动标成失败。动作标签是**带回执的归一化六维笛卡尔控制输入**，通过同一个 IK 适配器重放；不是实测位移，也不把 `J·Δq` 再当输入重复投影。配置/动作尺度随 `.pkl.json` 保留：模板满输入 50 ms 对应平移最多 0.25 mm、旋转 0.0025 rad 的请求；现有其他实验的 `ACTION_SCALE` 不可直接套用。

导出格式适配不等于在线训练已接入。`fr3_usb_insert` Gym 环境、任务复位、奖励分类器、Actor 的 POLICY/TELEOP/PAUSED 状态机与训练实验注册仍是下一阶段开发项。

## 离线验证与构建

```bash
scripts/fr3_usb_python.sh scripts/build_fr3_usb.py
scripts/fr3_usb_python.sh scripts/build_fr3_usb.py --test
scripts/fr3_usb_python.sh -m unittest discover -s tests -p test_fr3_usb_acquisition.py -v
scripts/fr3_usb_python.sh scripts/record_fr3_usb.py \
  --simulate --seconds 3 --output runs/fr3_usb_insert/sim-new-001
```

16 项 Python 测试覆盖时间因果性、时钟跳变、帧龄/时差、旋转插值、过期鼠标输入、原子落盘恢复、版本判定、动作与回执一致、最后观察与导出、运动前配置校验。C++ 测试不连接机器人，覆盖命令回放/未来时间、关节/负载/力限制和独立超时监控。此前贴近限位的姿态会被关节守卫拒绝，该情况也有测试。

## 本次原生异步控制接通

`async-hold-01` 完成 3 秒、60 个零输入命令、61 条观察，20.0008 Hz，最大回执延迟 2.25 ms，无机器人错误；停止后只读确认为 Idle、无错误。第一次零输入读数相对首帧最大偏移 0.183 mm，因此将零输入行为改为固定最后关节目标，避免每周期重新取实测关节值导致缓慢漂移；对应回归测试已加入。ZED 在发布数据前先等待 15 个时间戳连续递增的启动帧，发布后继续保留严格时钟回退/重复检查。具体首次试用范围、按钮操作与自动保存见简明操作指南。

修正后的 `async-hold-02` 再次完成 3 秒、60 个零输入命令、61 条观察，19.9997 Hz；目标关节值全程不变，位置读数相对首帧最大变化 0.0066 mm，最大回执延迟 2.195 ms。退出后再次读取为 Idle、无错误。该结果验证控制启动/零输入保持/正常退出，不替代鼠标各轴方向或接触插入验收。

### 左右按键映射恢复

用户更正了此前对物理左右按钮的识别，并明确要求恢复原映射。当前两份本地采集配置均为 `hold_button_index=0 / stop_button_index=1`：按钮 0（左键）按住运动，按钮 1（右键）结束。此前只读监听记录 `[0,1]` 本身有效，但不能据此继续声称该按钮为物理左键。保留可配置映射和输入异常诊断功能，启动命令不变。

## 非零鼠标输入后的保护停止

`teleop-20261014-205113-151504` 已保存 254 步，前 245 步为零输入，随后 9 步为带回执的非零输入，实测位置相对起点最大变化 0.1933 mm。后端原日志为 `Measured K-frame wrench exceeds limit`，前端显示连接重置。最后保存状态的估计力矩已接近 1 Nm 门槛，但旧代码没有保存精确触发采样，不能从旧记录断言是哪一项瞬间超限。用户确认无接触；停止后 Idle、当前及上次运动错误均为空。

前端已传递原生错误，后端给出力/力矩范数、阈值，并在停止后保存带原采样时间的故障状态。当时曾用 `translation_only=true` 隔离旋转输入；下面的修正已恢复受限六轴入口。官方异步位置接口按到达目标时零速度/零加速度的点到点方式工作，参见 [0.20.5 官方示例](https://github.com/frankarobotics/libfranka/blob/0.20.5/examples/async_position_control.cpp)，不能仅从低速均值推断动态估计力矩很小。

## 连续目标修正与负载排查（2026-10-14）

后续 `teleop-20261014-210027-158019` 和 `teleop-20261014-210556-160138` 都是 `duration_complete / ok=true`，并非报错。各保存 401 个观察、持续 20 秒；前一轮约 15.2 秒才开始非零输入，后一轮非零输入累计约 17.7 秒，最大位移分别为 1.02 mm、0.77 mm。后者估计力/力矩峰值 1.87 N / 0.915 Nm，尚未越限。

发现的控制实现问题：非零动作时用 `q_measured + Δq` 重建下一目标，只在零输入时保留上一目标。这种方式把跟踪偏差和测量变化混入每个增量，使运动速度受阻抗/摩擦/跟踪误差影响；不能把归一化输入解释为预期的连续速度。新版统一用 `q_target_previous + Δq`，在目标位置计算 Jacobian，增加平移/旋转输入起步和换向渐增，并按实际周期限制关节增量。松键/零输入立即停止累积目标；机器人内部点到点发生器处理最终停止。写前和状态回读都保留跟踪误差检查，防止目标无限积累。

用户随后确认当前全臂及工具 2 cm、3° 范围净空和线缆余量，故将平移调到 5 mm/s、旋转恢复为 0.005 rad/s；固定核验姿态和每轮起点都有限幅。重复启动不能扩大已确认范围。平移加速度请求上限 0.005 m/s²，旋转为 0.02 rad/s²；这是目标生成约束，不是对真实末端动态的独立测量。

只读负载回读仍为 1.05 kg，重心 `[-0.01,0,0.03] m`，惯量对角 `[0.001,0.0025,0.0017] kg·m²`。用户明确确认只更新质量，未重做重心/惯量。该配置是需完成的标定缺项，但不能凭当前记录认定它是旧超限的唯一根因。按 [RobotState 定义](https://github.com/frankarobotics/libfranka/blob/0.20.5/include/franka/robot_state.h)，外力矩估计来自关节测量与机器人动力学模型的差异，并不等同于独立末端力传感器读数；模型不匹配、运动瞬态及外部作用均可能影响。当前约 3 秒只读基线：287 样本，Idle、无错误，力最大 0.858 N，力矩最大 0.329 Nm，位置读数范围 0.014 mm。

新版额外记录 `dq_d/ddq_d/tau_J/tau_J_d/tau_ext_hat_filtered`、接触标志和完整负载参数；保护停止后保存约 3 秒的 100 Hz 状态历史和触发样本，支持对比静止、平移、旋转及加减速阶段。原始 5 N / 1 Nm 门槛未提高，也未扣除静态偏置。负载校验加入重心和惯量指纹，以便 Desk 参数变化后要求重新回读；这不代表指纹对应实物已标定。

新版 `v2-hold-1791983443910293231` 已实测 3 秒、60 个零输入命令和 61 个观察，20.0001 Hz，正常退出；16 项 Python 测试与 C++ 目标累积、起步、松键、关节速度/步长和保护测试通过。它验证新版启动和保持，不替代六轴非零运动或力矩根因验收。

负载根因闭环需整套 Hand、夹指、支架、双相机、固定随动线段的实际质量、相对法兰 F 的重心和惯量。优先采用装配 CAD 的质量属性加实际称重，再按平行轴定理合成；不要仅把总质量填到原 Hand 重心上。单一姿态、20 mm / 3° 的小范围轨迹不足以辨识完整负载，静态数据也不能辨识转动惯量。已有 `fr3_payload_fit.py` 是旧总成的附加质量诊断工具，当前已修改总质量，不得直接拿其输出覆盖整套总成参数。取得实际参数后在 Desk 更新、只读回读并同步指纹，再在同样保护阈值下依次核验静止、三轴平移、三轴旋转和组合输入；通过前不宣称负载问题或六轴验收完成。

### 新版非零运动：仍被力矩保护停止

`teleop-20261014-211328-163789` 保存 80 步后停止。触发状态完整保存：力范数 3.073919 N（阈值 5 N），力矩范数 1.002431 Nm（阈值 1 Nm）。触发时机器人错误和接触/碰撞标志均为空/零；这证明本次是本地保护触发，不证明现场没有外部作用。输入同时包含平移和旋转，旋转某轴达到归一化满输入，不能作为纯平移对照。

约 3 秒的故障前状态中，期望关节加速度 `ddq_d` 最大 3.2 rad/s²，期望/实测关节位置最大偏差约 0.000220 rad。输入渐增并不能直接限制机器人内部点到点发生器的加速度；当前原生异步接口只提供目标和最大关节速度参数。停机后的 3 秒只读静态回读为 Idle、无错误，力最大 0.660 N、力矩最大 0.385 Nm。现有证据支持继续排查运动相关估计残差，仍不能将其单独归因于惯量、重心、摩擦、线缆或控制瞬态。没有提高保护阈值，也没有改变机器人动力学参数。

用户目前不具备 CAD 质量属性或现场称量测量条件。之后补充线缆可能有拖拽、1.05 kg 只是大致重量。因此负载校准仍缺真实依据。先在静止状态整理线缆，设置随动余量和应力释放；固定随末端运动的短线段计入刚体模型，悬垂/牵拉部分必须处理走线，不能简单把整根重量加到负载或用固定偏置消除。

2026-10-14 最新只读 GET 安装配置：roll=-0.89334、pitch=-0.17455、yaw=-0.46335 rad，与用户左臂配置逐项一致。报告 `runs/fr3_usb_insert/mounting-recheck-1791983896488089481.json`。当前遥操使用机器人内部关节阻抗控制，不自行计算/叠加重力补偿，也未写安装角度；软件配置一致不等于独立测量了实际机械底座方向。

### 线缆整理后的只读对照

用户确认线缆已支撑、留出随动余量后，采集 8 秒、781 个静止样本，没有启动运动或写入参数。与之前同姿态 296 个样本相比：平均估计力范数 0.596→0.324 N，平均力矩范数 0.374→0.234 Nm，最大力矩范数 0.385→0.248 Nm。关节均值最大变化 0.000253 rad（约 0.0145°），整理后采样期间关节范围最大 0.0000174 rad；始终 Idle、无错误。完整结果位于 `runs/fr3_usb_insert/cable-supported-static-1791984192410285219/comparison.json`。

该变化支持线缆牵拉贡献了部分静态残差，但单次前后对比不能完全排除时间变化、微小姿态变化或其他因素，也不能证明运动时不再拉扯。重量、重心和惯量仍未重新标定。新增 `--motion-mode translation|rotation|all` 和启动器第二个参数，强制屏蔽非测试类输入；模式保存在 session 元数据，原始六轴输入保持可追溯。开关离线测试通过，未因此自动发起新的运动测试。

### 整理线缆后的纯平移仍触发门槛

用户执行 `teleop-20261014-212545-172956`：170 个已保存观察，29 个非零动作，发送的旋转分量全部为零。实测平移最大 3.58796 mm、姿态变化最大 0.00999°，关节期望/实测跟踪误差最大 0.0002104 rad。触发值为力 3.870833 N、力矩 1.001212 Nm；机器人错误、接触和碰撞标志未置位。期望关节加速度最大 2.4552 rad/s²。触发前旋钮曾回零约 0.3 秒，随后再次产生非零输入。详细结果保存在该目录的 `fault-analysis.json`。

这确认旋转输入不是触发的必要条件，且目标累积修改后已产生毫米级平移。固定刚体负载的重力残差在工具姿态基本不变时应近似恒定，因此不能把运动过程中的力矩增长全部归因于静态重心偏差。此判断不排除负载动力学误差、线缆作用变化、摩擦或估计器瞬态。

需要明确纠正：5 N / 1 Nm 是最初保守的局部试跑门槛，依据包括静止回读，并未完成运动中正常残差范围标定；它不是厂商的碰撞阈值，越限也不能单独证明真实接触。官方 `setCollisionBehavior` 文档区分加减速与恒速门槛，并说明动态运动中的估计受模型误差影响。不能把其示例数值直接移植到本地范数守卫，也不凭一次超限提高门槛。接触判定仍未完成验证。

本轮之后只读取状态，没有再运动或修改门槛/负载。停机后的读取返回 `RobotMode.Other`，因此该段 `post-stop-static.json` **不作为合格的 Idle 静止对照**，不与此前静态数据混合拟合。后续需要在明确机器人模式、实际负载及走线条件下，验证正常动态残差与保护判据；当前停止重复同一运动试验。

## 2026-10-15 阈值核查与执行方案

下面的新方案取代“继续用 1 Nm 反复试跑”的做法，但没有证明当前动力学模型或接触识别已正确。

### 查到的实际源码配置

| 来源 | 末端碰撞阈值 | 关节外力矩阈值 | 适用解释 |
| --- | --- | --- | --- |
| 本地旧软件守卫 | K 系合力范数 5 N，合力矩范数 1 Nm | 另有位置/跟踪守卫 | 我们添加的试跑门槛，不是 Franka 默认值 |
| libfranka 0.20.5 `examples_common.cpp` | 常速每轴 10 N / 10 Nm；加减速每轴 20 N / 20 Nm | 常速每关节 10 Nm，加减速每关节 20 Nm | 官方异步示例调用此函数；上下阈值相同；示例值不是通用安全认证值 |
| `franka_ros` 0.10.0 `franka_control_node.yaml` | 每轴 20 N / 25 Nm，常速与加减速相同 | `[20,20,18,18,16,14,12]` Nm | HIL-SERL 启动链依赖此 ROS 包，但不固定版本，不能当作当前 FR3 的读回值 |
| libfranka 0.20.5 笛卡尔阻抗示例 | 每轴 100 N / 100 Nm | 每关节 100 Nm | 源码明确警告阈值高；本工位不采用 |

依据：

- [libfranka 0.20.5 示例默认行为](https://github.com/frankarobotics/libfranka/blob/0.20.5/examples/examples_common.cpp#L10-L16)、[异步示例调用及点到点语义](https://github.com/frankarobotics/libfranka/blob/0.20.5/examples/async_position_control.cpp#L30-L58)。
- [franka_ros 0.10.0 碰撞配置](https://github.com/frankarobotics/franka_ros/blob/0.10.0/franka_control/config/franka_control_node.yaml#L19-L29)。
- [HIL-SERL 控制器启动文件，固定提交 1f140ef](https://github.com/rail-berkeley/serl_franka_controllers/blob/1f140ef0d8e3fc443569c193d3ede1856e50d521/launch/impedance.launch)。它引入 `franka_control.launch`，自身没有 1 Nm 合量停止条件，也没有在控制器源码覆写碰撞阈值。当前工作区未找到该 ROS 包的本地部署配置；本工位实际运行自建原生异步桥，不是该 ROS 启动链。
- [HIL-SERL USB 任务配置，固定提交 c32939b](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/experiments/usb_pickup_insertion/config.py#L54-L93)、[实际阻抗计算](https://github.com/rail-berkeley/serl_franka_controllers/blob/1f140ef0d8e3fc443569c193d3ede1856e50d521/src/cartesian_impedance_controller.cpp)。平移刚度 2000 N/m，旋转刚度 150 Nm/rad；COMPLIANCE 下平移误差限幅对应弹性项约 7–12 N/轴，转动误差限幅对应弹性项 2.25–3 Nm/轴；PRECISION 对应 20 N/轴、4.5 Nm/轴。这里转动误差是四元数向量部分，不能直接把 clip 当作实际旋转角度。上述乘积仅为弹性项，不包含阻尼、积分、零空间作用，**不是实测外力上限或碰撞阈值**。
- [官方阻抗示例高阈值警告](https://github.com/frankarobotics/libfranka/blob/0.20.5/examples/cartesian_impedance_control.cpp#L54-L58)。

这些数据说明 1 Nm 并非“正常遥操作必须满足”的通用标准，但不能由其他实验室的阈值推导当前装配的安全接触力。各轴阈值与三维合量也不同，例如两个转动分量各 0.8 Nm，范数已达 1.13 Nm。

### 可直接执行的受限空中配置

新增 `configs/local/fr3_usb_free_space_v2_limits.json`，由原配置复制。软件始终对原始 K 系估计力/力矩的范数检查 **10 N / 3 Nm**，不减静态偏置、不忽略加速阶段、不加入超限延迟。选择依据是：低于官方示例的转动力矩各轴数量级，保留比本次约 1 Nm 动态残差更大的余量；10 N 与官方常速单轴力参考相同，但合量判断更严格。**3 Nm 是工程候选值，不能由现有截断轨迹证明足够，也不是从 HIL-SERL 弹性项推导出的安全值。**

控制开始前检查静止 Idle、负载指纹、姿态和关节范围，再调用 `setCollisionBehavior` 写入上述 libfranka 0.20.5 示例的八组数组。写入失败则不启动控制。`native.log` 中 `collision_configuration` 记录成功写入及完整参数；这只是 API 成功回执，不是参数读回。没有调用 `setJointImpedance`、`setCartesianImpedance` 或 `setLoad`。先前机器人碰撞参数未知，**退出不恢复旧参数**；后续程序应显式设置自己的碰撞行为，旧 `legacy` 入口只保留当时参数。

保留 20 Hz 输入、5 mm/s、0.005 rad/s、20 mm 和 3° 的双重会话/固定空间限制，以及按住使能、跟踪误差、关节限位、通信看门狗和相机时间检查。质量、重心和惯量指纹保持原值，仅核对没有变更，不代表它们符合实物。这个配置不用于接触插入或拖拽示教。

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/fr3_teleop.sh 60 all free-space-v2
```

本轮只安排一次完整验收，在同一回合内覆盖三轴平移、三轴小幅旋转、正反向和松键保持，再留几秒零输入。观察目标是实际响应、无机器人错误和完整数据，而不是证明“阈值越大越好”。通过范围仅限当前净空及负载条件；未覆盖的方向不算通过。若仍超限或出现跟踪/机器人错误，结束此候选方案，**不继续上调至 5/10/25 Nm、不自动恢复重启**。

后续失败处理固定为：利用保存的触发前状态区分与 `ddq_d`/输入切换相关的残差，先补真实负载模型，再评估连续笛卡尔阻抗底层。现有原生异步接口是实验性点到点，输入渐增不等于其内部加速度受控；HIL-SERL 是实时力矩阻抗环，不能靠改一个刚度参数等价替换。若需迁移，20 Hz 鼠标和采集层可继续复用，底层另用与 FR3 5.9.2/libfranka 匹配的实时控制进程。其部署、参数和硬件验收属于后续工作，当前没有假装已迁移完成。

### 离线验证与边界

- C++ 测试验证八组碰撞数组的顺序、长度、值，错误配置拒绝、参数写入失败传播，以及软件合量超限和 NaN 拒绝；原有关节、负载、积分、限速与看门狗测试保留。
- 两份最新故障日志各 301 个原生状态，旧软件门槛各触发一次，新门槛均不触发；最大已记录力分别 3.074 / 4.428 N，最大力矩 1.00243 / 1.00121 Nm。**第二轮触发瞬间 3.871 N 并非全过程峰值。**报告在 `runs/fr3_usb_insert/threshold-research/report.json`，源码快照与哈希在同目录。
- 本次研究和构建没有连接机器人、写入机器人参数或启动运动。新参数尚未实机验收，历史离线通过不能推断 1 Nm 截断点之后的实际峰值，更不能证明负载误差根治。

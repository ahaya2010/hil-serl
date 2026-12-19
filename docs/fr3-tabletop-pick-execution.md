# FR3 平台抓瓶执行记录

更新：2026-10-07。任务为用户指定的平台矿泉水瓶，ZED Mini 已固定，D405 在末端。已完成双相机/机器人状态记录、画面检查、HIL-SERL 离线契约及两次受限空夹爪试动。瓶子无水；尚未执行夹爪动作、抓取或真机训练。

## 已实现和验证

- 新增 `fr3_tabletop_pick` 实验，使用 `single-arm-learned-gripper`；策略图像键为 `wrist_1/side_policy`，奖励图像键为 `side_classifier`，七维动作、23 维状态。状态字段和单位在 `tabletop_pick/env.py` 中明确。
- `fake_env=True` 可供 BC/Learner 构造空间；真实环境构造、`reset()` 和 `step()` 当前明确拒绝动作，不会隐式调用旧任务的自动清错或复位。
- 扩展既有 C++ D405/ZED 工具，保留原调用方式，新增逐帧序列、主机单调接收时间和可选启动屏障。屏障只协调进程开始，不是相机曝光同步。
- 新增同时采集入口、序列完整性检查、一对一候选帧配对、同一 ZED 帧生成策略/分类器图像，以及显式人工视觉区域记录。原始图像、SDK 元数据和逐帧时间均存入忽略目录。
- 在 `hilserl` 中重新注册当前 `serl_robot_infra` editable 包，使新增包可被既有训练入口导入；使用 `--no-deps --no-build-isolation`，没有安装 ZED Python 绑定或改变第三方依赖。
- 16 项新离线测试及原 18 项瓶子计划测试通过；新 Python 模块编译检查通过，两个相机 C++ 目标编译成功。
- 使用现有预训练 ResNet 编码器，BC 和单臂混合 SAC 各完成一次合成批次更新并输出七维动作，参数均发生变化。这验证数据/模型接口，不是抓取策略训练或性能验证。[离线训练检查报告](../runs/fr3_tabletop_pick/smoke-20261007T090444Z-8588a6/report.json)

## 双相机实测

首次逐帧保存 ZED PNG 时仅约 6.49 FPS，45 帧中仅 20 对满足候选配对条件；该次报告保留为失败记录。改用原始 RGB 序列保存后复测：[采集报告](../runs/fr3_tabletop_pick/capture-20261007T090409Z-fecade/report.json)。

| 项目 | 结果 |
| --- | --- |
| D405 | 45 帧，约 15.00 FPS，RGB-D 均成功读取 |
| ZED Mini | 45 帧，约 15.00 FPS，左右目 RGB 成功读取，深度仍关闭 |
| 候选配对 | 45/45，帧不重复使用，最大主机接收时差约 6.78 ms |
| D405 整幅深度有效比例 | 平均约 69.37%，不能当作瓶身测距准确率 |
| 控制状态 | 未读取同步机器人状态，未发送运动；相机外参和曝光时钟映射未验收 |

采集诊断的 `ok=true` 只表示两路序列通过解码、时间递增、非空图像和候选配对条件。`geometry_qualified=false` 始终保留；75 ms 为本轮接收时间配对阈值，不是可用于真机运动的同步精度要求。

两路画面均可见同一个横放透明矿泉水瓶。ZED 能看见平台与夹爪，但机械臂遮挡瓶身一部分；D405 能看见标签和局部瓶身，瓶底出画。因此当前机位通过“找到目标”的检查，还没有验证完整抓起过程中的可见性。

- [D405 原始预览](../runs/fr3_tabletop_pick/capture-20261007T090409Z-fecade/d405_preview.png)
- [ZED 原始预览](../runs/fr3_tabletop_pick/capture-20261007T090409Z-fecade/zed_preview.png)
- [ZED 瓶子候选区域](../runs/fr3_tabletop_pick/inspection-20261007T090557Z-4111c5/zed_roi.png)
- [视觉区域与深度统计](../runs/fr3_tabletop_pick/inspection-20261007T090557Z-4111c5/inspection.json)

D405 标签附近候选区域的深度有效比例约 77.08%，10/50/90 分位深度约为 0.158/0.169/0.212 m。这只是矩形区域统计，可能混入背景和错误匹配，不能作为抓取点深度。区域来自本次画面审阅，`automatic_detection_validated=false`，没有将其宣称为已训练的自动检测器。

## 可重复执行的入口

在仓库根目录、Python 3.10 `hilserl` 环境下执行。相机采集时应避免 Viewer 占用设备。

```bash
export HILSERL_PYTHON="$HOME/miniforge3/envs/hilserl/bin/python3.10"

# 使用已有的本地 CMake 配置；仅构建相机目标。
cmake --build runs/fr3_bottle/native --target d405_capture zed_capture -j 2

# 只读同时采集；每次新建目录，不覆盖既有报告。
"$HILSERL_PYTHON" -B scripts/fr3_tabletop_pick.py capture --frames 45

# 离线空间、replay 及可选模型更新检查，全部为合成数据。
"$HILSERL_PYTHON" -B scripts/fr3_tabletop_pick.py smoke --agents

# 只读列出当前运动接入缺口。
"$HILSERL_PYTHON" -B scripts/fr3_tabletop_pick.py status

PYTHONPATH=serl_robot_infra:examples:serl_launcher \
  "$HILSERL_PYTHON" -B -m unittest discover -s tests -p test_tabletop_pick.py -v
```

若有多台同类相机，通过 `FR3_D405_SERIAL`、`FR3_ZED_SERIAL` 指定；实际序列号不写入提交的模板。首次在另一台机器构建时，应按旧相机工具要求提供 RealSense SDK 路径并启用 `FR3_BUILD_ZED`，不能假定本机忽略目录里的 CMake 缓存可迁移。

`inspect` 用于保存对已采集画面的显式区域审阅，像素框必须以对应原图为依据：

```bash
"$HILSERL_PYTHON" -B scripts/fr3_tabletop_pick.py inspect \
  --capture-dir runs/fr3_tabletop_pick/capture-20261007T090409Z-fecade \
  --d405-roi 295 225 390 335 --zed-roi 270 365 365 530
```

## 下一步依赖

本地任务配置为 `configs/local/fr3_tabletop_pick.json`，模板为 `configs/fr3_tabletop_pick/task.example.json`。用户已要求假设 D405 末端负载配置完成，因此记录为 `assumed_by_user_2026-10-07`；没有将该假设写成实测验证，也没有修改机器人负载配置。

当前优先采用局部图像伺服，不要求先取得完整相机外参或标定板。后续需要：

1. 示教观察/预抓取/抓取参考，确定夹指和图像目标的对应、抓取高度以及局部活动范围。
2. 验证实际微小运动响应，再在固定姿态下用实测位移和图像位移拟合局部映射；当前两次 +Z 试动不足以拟合 XY 雅可比，也未达到名义位移。
3. 选定适合空塑料瓶的夹爪力、速度和开口，接通逐步抓取与成功判定。当前没有下发夹爪命令。
4. 验收停止/接管与环境后端；手动参考点和试动诊断不是已可用于 HIL-SERL 的完整回合。
5. 完整三维定位扩展另行进行手眼、ZED 基座外参、TCP 和曝光时钟验证。ZED 深度当前仍关闭。

## 2026-10-07 受限试动与联合记录

用户明确授权观察运动引起的图像变化，并确认在机械臂旁、可操作实体停止按钮、夹爪为空且与周边有间隙。本轮按其要求假设末端负载已配置；读回质量、重心及惯量已原样保存，未修改负载、碰撞阈值或阻抗参数。

CPU 6 的 30 s 调度诊断最大延迟为 97 μs，通过本工具 100 μs 候选门槛；这只是一段测量，不代表完整实时/停止验收。[诊断报告](../runs/fr3_bottle/rt-check-20261007T092457Z-5ac518/report.json)

两次分开审核的试动均为空夹爪、沿基座 +Z 请求 2 mm，轨迹 4 s、末尾保持约 0.5 s，姿态目标固定。运行时限制包括：相对起点 ±4 mm 末端范围、各关节相对起点 ±0.05 rad、关节速度 0.05 rad/s、外力 8 N、外力矩 3 Nm、位置跟随误差 3 mm、姿态跟随误差 0.02 rad、反馈周期不超过 2 ms。局部包围盒不是整臂碰撞模型。没有自动重试、返回、清错或夹持。

| 项目 | 第一次 | 第二次（增加控制中日志） |
| --- | --- | --- |
| 实测 XYZ 增量，mm | −0.200 / +0.511 / +0.061 | −0.105 / +0.371 / +0.222 |
| 控制回调次数 | 4502 | 4502 |
| 最大反馈周期 | 1 ms | 1 ms |
| 1 s 后最低命令成功率 | 1.0 | 1.0 |
| 结束后状态 | Idle，无错误 | Idle，无错误 |
| 记录 | [第一次执行](../runs/fr3_tabletop_pick/probe-20261007T095614Z/execution.json) | [第二次分析](../runs/fr3_tabletop_pick/probe-20261007T095749Z/analysis.json) |

第二次末尾的机器人指令位姿与请求位姿一致，**实际末端与请求仍差约 1.82 mm**。因此 `execution.ok=true` 仅表示完成该次有容差的控制流程，不能解释为准确移动 2 mm。没有据此增加运动幅度或开始下降抓取；位置偏差的物理/控制原因尚未确认。第二次预分配内存记录 218 条目标、机器人指令、实测位姿、关节角/速度/力矩与外力，在退出实时循环后写盘。

图像诊断在人工选定的瓶身标签 ROI 做正反向 LK 跟踪：两次 D405 中值像素增量分别约为 (−0.54, −1.14)、(−0.44, −1.03)；ZED 对应约为 (−0.10, −0.12)、(−0.004, +0.016)。这是局部图像变化证据，不是自动识别验收或无接触证明。[图像变化记录](../runs/fr3_tabletop_pick/probe-20261007T095749Z/image_changes.json)

## 手动接管与示教

当前不需要 SpaceMouse。先采用 **停点示教**，每个点停稳后采集；没有把手推机械臂的位置差直接伪装成策略动作。

1. **先停止自动控制。** 等控制进程退出、机器人静止后再接近。紧急情况使用现场实体停止装置，不依赖聊天消息。程序不会在示教结束后自动恢复运动。
2. 在 Desk 进入 **Programming**。首轮优先选择仅平移的 Guiding 模式，尽量保持末端朝向，避免把旋转混入局部平移标定。
3. 握持 Pilot-Grip，**半按使能按钮至中间位置，同时按住引导按钮**，缓慢手动摆位。松开使能按钮或全按到底会停止引导；重新引导前先完全松开再半按。不要强推未进入引导模式的机械臂。按钮与模式说明参见 [FR3 官方手册，第 42–43 页](https://www.franka.de/hubfs/Product%20Manual%20Franka%20Research%203_R02210_1.5_EN-1.pdf)。
4. 到达示教点后松开按钮，停稳，手离开夹爪与相机视野，再告知需要记录的点名。Pilot 上的 Teach 按钮没有接到本项目的记录触发，按它不会自动保存本项目数据。
5. 记录需要 FCI 可读取状态。Programming/引导期间的可读性尚未现场验证；若读不到，先完成引导、再切回 Execution 并启用 FCI，随后运行只读记录。切回模式后不启动运动程序；记录命令没有运动 API。

建议依次示教：

- `observation`：瓶子上方有明确间隙，D405 能看到标签和瓶身，ZED 能看到瓶子/夹爪。
- `pregrasp`：两指方向与计划夹持方向一致，在实际夹持位置上方留有间隙。
- `grasp_reference`：在前两点审核后，再给出两指位于瓶身两侧的参考位置，先保持张开、不挤压瓶身。该点用于确定图像对齐目标和高度，不能直接自动重放整条路径。

第一轮只需观察位，不要求立即手动闭爪或完成整段抓取。

### 记录命令及数据内容

在仓库根目录，沿用现场已设置的 `FR3_ROBOT_HOST`；地址不写入源码。构建并采集：

```bash
cmake --build runs/fr3_bottle/native --target fr3_read_state fr3_record_state -j 2
conda run -n hilserl python -B scripts/fr3_tabletop_pick.py capture \
  --record-state --frames 45 --label observation
```

每次新建 `runs/fr3_tabletop_pick/capture-*/`，不覆盖既有点。录制期间保持静止，实际耗时包括相机启动/预热，不只是 45 帧的 3 s。

| 文件 | 保存内容 |
| --- | --- |
| `d405/frame-*/` | 原始 RGB、对齐深度；深度单位比例及内参在 `d405/camera.json` |
| `zed/frame-*/` | 同帧左右目 RGB；ZED 深度关闭 |
| `arm_states.jsonl` | 约 50 Hz 的 7 关节 `q`（rad）、`dq`（rad/s）、`tau_J`/外力矩估计（Nm）、实际/指令末端位姿、外力估计、模式及错误状态 |
| `robot_before.json` / `robot_after.json` | 首尾完整机器人与夹爪快照，包括工具/负载、夹爪宽度、是否夹住；夹爪不是连续 50 Hz 采样 |
| `image_states.json` | 每张配对图对应的最近机器人样本索引和接收时间差 |
| `report.json` | 点名、采集质量、静止检查结果、是否含动作标签等 |

`O_T_EE` 是基座到已配置 EE 的 **4×4 列主序**矩阵，平移单位米；并不自动等于物理夹持中心。机器人和相机共同记录主机 monotonic 接收时间，设备原始时间保留。接收时间对应不等于曝光硬件同步，不对运动中的图像做未经验证的精确三维融合。

记录器只有读取接口，最多运行 120 s。当前检查要求相机帧被机器人状态覆盖、最近接收时间差和区间采样间隔不超过 60 ms、没有错误、全程 Idle 或全程 UserStopped、关节角跨度不超过 0.005 rad、速度不超过 0.01 rad/s、末端位置跨度范数不超过 2 mm；超限保留原始数据但不认定为合格停稳参考。

[最新联合记录](../runs/fr3_tabletop_pick/capture-20261007T095823Z-4b0281/report.json)：两路各 45 帧、约 15 FPS，45 对匹配，最大相机接收差约 8.00 ms，机器人 395 条状态，图像期间最大状态间隔约 21.05 ms，停稳检查通过。采集进程不与机械臂运动控制进程争用 FCI；控制过程的状态由控制回调自己记录。

目前这些是参考点/诊断数据，`action_labels_available=false`。下一步先完成手动参考与运动响应验证，再实现受控遥操作/真实执行动作记录和回合导出，供现有 BC/HIL-SERL 使用；不能把这几秒状态或图像当作成功示教数据训练。

## 已接收用户抓取参考位

用户手动摆位后表示“直接闭爪即可抓到”。已采集[参考点记录](../runs/fr3_tabletop_pick/capture-20261007T100114Z-3043dd/reference_qualification.json)：双相机各 45 帧、45 对匹配，机器人 395 条状态；末端位置跨度约 0.014 mm，机器人全程 UserStopped、无错误。保存的夹爪开口约 79.24 mm；没有闭爪或抬升。

- [D405 抓取参考图](../runs/fr3_tabletop_pick/capture-20261007T100114Z-3043dd/d405_preview.png)
- [ZED 抓取参考图](../runs/fr3_tabletop_pick/capture-20261007T100114Z-3043dd/zed_preview.png)
- [完整关节/末端/夹爪快照](../runs/fr3_tabletop_pick/capture-20261007T100114Z-3043dd/robot_after.json)

原始 `report.json` 因旧校验器只接受 Idle 而给出 `ok=false`，原文件保留。根据本机 libfranka 的枚举定义，UserStopped 可作为只读静止示教参考；已修正该校验并新增测试，用单独 `reference_qualification.json` 记录重新判定依据。运动执行器仍要求 Idle，记录器不解除停止、不清错、不授权运动。

此点保存为 `grasp_reference_user`，不是已验证抓取成功。两指附近可见瓶身，D405 近距离画面中标签部分被遮挡；后续应在离开物体的预抓取参考位选择可持续跟踪的纹理。用户手动改变了位置和朝向，因此旧姿态下的图像变化记录不能直接用作当前局部映射，配置中保持 `jacobian_validation=null`。

## 从新位置返回抓取参考的尝试

用户拿开机械臂后授权返回参考位并抓取。开始时出现短暂 Get Robot Model 读取失败，随后可读但为 UserStopped；现场切回 Execution 后，确认 Idle 才发送运动。没有执行自动清错或解除停止。

新位置比参考位高约 106 mm，水平距离约 123 mm，姿态差约 10.3°。新增 `tabletop_pick/reference.py` 和 `scripts/fr3_reference_step.py`：先在上方分段对齐朝向，再保持高度平移，最后分段下降。最终首次接近目标留在参考位上方 3 mm，保留跟随偏差余量；这只是基于示教与画面审核的局部路径，不是碰撞规划或视觉伺服。每次入口只执行一个点，不自动串联、重试、清错或闭爪；上一步没有成功完成记录，下一步会被拒绝。

已保存两份 22 段候选路径，但都只尝试了首个朝向段，没有完成路径：

1. **原笛卡尔阻抗模式**：3.101 s 时位置跟随误差超过 3 mm，中止后末端相对预期位置差约 3.10 mm。[执行记录](../runs/fr3_tabletop_pick/return-20261007T100739Z/step-00-e4e02c/execution.json)
2. 核对本机 libfranka 0.20.5 头文件及[同版本官方位置轨迹示例](https://raw.githubusercontent.com/frankarobotics/libfranka/0.20.5/examples/generate_cartesian_pose_motion.cpp)，增加显式 `--joint-impedance` 选项；原命令默认行为仍保留，报告记录所选模式，没有设置新的阻抗增益或碰撞阈值。
3. **关节阻抗模式的 2 mm +Z 对比**：实测 +1.828 mm，最终位置误差约 0.230 mm，反馈周期 1 ms，结束 Idle、无错误。这只证明该次位置跟随改善，不能据此确定此前误差的完整根因。[对比报告](../runs/fr3_tabletop_pick/joint-probe-20261007T101051Z/analysis.json)
4. **重新生成路径后的朝向段**：1.629 s 时触发 `External force/torque limit exceeded`。位置误差约 0.346 mm；最后保存的 50 Hz 样本力范数约 5.52 N、力矩范数约 2.95 Nm，设定限制仍是 8 N / 3 Nm。旧合并错误和采样间隔不能精确判定触发瞬间的力或力矩；邻近样本提示力矩接近限制。[诊断](../runs/fr3_tabletop_pick/return-joint-20261007T101138Z/step-00-c5dd74/diagnosis.json)

两次受限中止后，立即读回均短暂出现 Reflex / `communication_constraints_violation`。第一次后续只读采集已读到 Idle、无错误；本程序没有自动恢复。已记录中止与错误出现的顺序，但不能仅凭正常的中止前反馈周期判定通信错误的根因。

**实际结果：未执行水平接近、下降、闭爪或抓起。** 没有放宽力/力矩或误差门限继续运行。下一步需要现场检查转腕时有无线缆牵拉/接触，及实际工具负载是否包含 D405/支架；此前用户要求采用的负载假设保留，但不能据此解释新的保护触发。读回仍为末端 0.73 kg、额外负载 0 kg，此数值本身不能证明已包含实际安装物。

为便于下一次诊断，执行器新增精确触发帧保存，并把力与力矩超限拆成不同错误；这项日志改动已编译，尚未通过新的真机运动验证。新增 4 项离线路径测试通过。待原因核对后先重新验证空中小幅运动，再继续接近；旧未完成路径不可直接跳过失败段执行后续点。

## 急停保持期间的离线验证

用户已说明启用急停，要求先测试其他部分。本轮没有打开机器人或相机，没有发送运动/夹爪/清错命令，也没有解除或绕过急停。后续在未明确恢复真机测试前继续以离线工作为限。

修复并验证了三个入口行为：

- `scripts/fr3_reference_step.py` 必须显式选择 `--state-json`（离线）或 `--execute`（真机），二者互斥。离线入口只加载保存的状态，只允许调用原生 `--check`，生成请求的 `reviewed=0`，不能直接用于原生运动执行。
- 运动启动前原子写入 `attempted-XX.json`；失败、进程启动失败或中断后保留。已尝试的段不能在原计划里再次启动；上一步缺少成功完成记录也不能继续下一段。对旧记录同时检查已有 `execution.json`。
- 控制返回成功后，还须由新状态复核 Idle/无错误、位置/方向误差、停稳、空夹爪及开口、工具/负载一致性；复核不通过不写成功完成标记。

[离线检查报告](../runs/fr3_tabletop_pick/offline-audit-20261007T101852Z-7c7a59/report.json)：

| 检查 | 结果 |
| --- | --- |
| Python 单元/故障注入测试 | 26 项通过；真机子进程均被 mock 或禁止 |
| 22 段名义轨迹 | 全部通过原生 `--check` |
| 9 类非法请求 | 全部被拒绝：零速度、过大力/力矩、时长不足、非有限质量、非法 reviewed、越界位姿、非刚体矩阵、空关节范围 |
| 历史采集回放 | 6 组记录；240 组 D405 RGB-D、240 组 ZED 左右目图像全部解码 |
| 时间关联 | 238 对图像、2,175 条机器人状态，6 组均通过静止参考检查 |
| HIL-SERL 图像输入 | 每组中间帧生成三个 `(1,128,128,3)` uint8 图像；没有添加虚构动作或成功标签 |
| 网络隔离 | `strace -f -e trace=network` 对离线入口及原生子进程没有记录网络系统调用；[跟踪日志](../runs/fr3_tabletop_pick/offline-audit-20261007T101852Z-7c7a59/offline-network.trace) |

名义轨迹检查从第二段起使用假设的前一段目标位姿，保留保存快照的关节参数；它验证传输格式、刚体插值、速度和位置边界，**没有验证逆运动学、整臂碰撞或实际跟随**。图像接收时间关联仍不等于曝光同步。原始故障记录与抓取参考记录均保留。

[历史控制对比图](../runs/fr3_tabletop_pick/offline-audit-20261007T101852Z-7c7a59/control_diagnostics.png)展示两种模式的 +Z 试动和两次转腕中止前的反馈。不同试次起始姿态不同；图中差异不能单独证明控制模式是全部根因。旧 50 Hz 日志没有保存精确超限瞬间，故没有从图中虚构触发数值。

在仓库根目录可重复执行纯离线检查（示例依赖本机已有忽略目录记录）：

```bash
# 不设置机器人地址也能运行；不会调用 fr3_read_state。
env -u FR3_ROBOT_HOST conda run -n hilserl python -B scripts/fr3_reference_step.py \
  --plan runs/fr3_tabletop_pick/return-joint-20261007T101138Z/plan.json --index 0 \
  --state-json runs/fr3_tabletop_pick/joint-probe-20261007T101051Z/after.json

# 整条名义路径、非法请求、保存图像和状态回放。
env -u FR3_ROBOT_HOST conda run -n hilserl python -B scripts/verify_tabletop_offline.py \
  --plan runs/fr3_tabletop_pick/return-joint-20261007T101138Z/plan.json \
  --state-json runs/fr3_tabletop_pick/joint-probe-20261007T101051Z/after.json \
  --capture runs/fr3_tabletop_pick/capture-20261007T100114Z-3043dd

PYTHONPATH=serl_robot_infra:examples:serl_launcher \
  conda run -n hilserl python -B -m unittest discover -s tests -p 'test_tabletop_*.py' -v
```

本轮没有重新运行已通过且未改动的 BC/SAC 合成更新，也没有把上述参考图像转成真实抓取示教训练集。

## 用户恢复急停后请求 5 cm 平移测试

用户明确恢复真机移动测试，要求看到约 5 cm 实际动作。准备采用保持当前朝向、沿基座 +Z 向上累计 50 mm 的方案，分成五个不超过 10 mm 的段；沿用关节阻抗模式及原有力/力矩、跟随误差和速度限制。`upward_test_waypoints` 的方向、总幅度、分段上限及非法输入测试通过，相关路径测试现为 5 项。

本轮初始读取仍显示 `cartesian_reflex`，机械臂模式为 Other，夹爪提示 FCI 连接被拒绝。已请求现场检查线缆/支架、正常恢复 Desk 错误与 Execution/FCI，并确认上方 5 cm 间隙。等待就绪期间没有下发任何运动或夹爪命令。

- [初次联合采集失败报告](../runs/fr3_tabletop_pick/capture-20261007T124149Z-92c602/report.json)
- [仅双相机观察报告](../runs/fr3_tabletop_pick/capture-20261007T124158Z-22c644/report.json)：两路各 20 帧，19 对匹配。
- [本轮 30 s 调度诊断](../runs/fr3_bottle/rt-check-20261007T124254Z-0f31b3/report.json)：CPU 6 最大延迟 112 μs，未通过原 100 μs 候选门槛；不是已通过的实时控制验收，也不是 Franka 官方失败门槛。

尚未取得本轮 5 cm 实测位移，不能把已准备的轨迹写成执行成功。后续必须重新读取现场实际状态，不使用故障状态快照直接启动。

## 5 cm 平移测试实测结果

用户回复现场已就绪后，重新读取确认为 Idle、无错误、夹爪为空，才开始新计划。[完整汇总](../runs/fr3_tabletop_pick/translation-5cm-20261007T124555Z/summary.json)

采用关节阻抗模式，保持起始朝向和水平目标位置，基座 +Z 方向每段请求 10 mm，累计目标 50 mm。保留 8 N 外力、3 Nm 外力矩、3 mm 跟随误差及其他既有执行限制，没有放宽阈值。

| 段 | 实际 Z 增量 | 结果 |
| --- | --- | --- |
| 1 | 9.780 mm | 完成，最终位置误差 0.241 mm |
| 2 | 9.996 mm | 完成，最终位置误差 0.285 mm |
| 3 | 2.352 mm | 2.117 s 时触发外力矩限制并中止 |

相对本轮初始实测位姿，最终累计增量为 X −0.432 mm、Y +0.259 mm、**Z +22.120 mm**，朝向实际变化约 0.114°。**没有达到 50 mm 目标**。第四、第五段未启动，未闭爪，未自动返回。

此次新增精确触发帧记录已在真机中生效：触发帧外力矩范数 **3.000166 Nm**，外力范数 **5.496984 N**，明确错误为 `External torque limit exceeded`。三段的最大反馈周期均为 1 ms，1 s 后最低命令成功率均为 1.0；本次停止由执行器的外力矩门限触发，不能用正常通信指标排除所有其他控制或物理问题。

中止后立即读到 Reflex / `communication_constraints_violation`；后续[只读静止采集](../runs/fr3_tabletop_pick/capture-20261007T124710Z-ad8120/report.json)已读到 Idle、无错误，程序没有发送清错或恢复命令。该次两路相机各 30 帧、机器人 297 条状态，停稳检查通过。

[运动期间部分双相机记录](../runs/fr3_tabletop_pick/capture-20261007T124613Z-7eb776/report.json)覆盖第二段后半段及之后的短暂停顿：两路各 120 帧、119 对匹配。它不是完整五段视频，不能用相机入口自己的 `motion_sent=false` 推断同一时段没有独立控制进程运行；机械臂控制证据以本轮逐段日志为准。

此次可确认机械臂实际完成了可见平移，仍不能宣称完整 5 cm 测试或抓取通过。力矩随上移逐步接近门限，原因未定；下一次运动前仍需核对实际负载、线缆牵拉及外力估计，不通过提高阈值来完成剩余距离。

## 照片后的负载与力矩复核

后续发现此前 3 N·m 监控使用了包含力臂项的 O 力矩表示；上次触发帧推算的 K 局部力矩约 1.234 N·m，并非已证实的末端局部力矩超限。已修正为直接监控 K 字段并补齐日志，尚未进行修正后的运动测试。当前末端配置仍为原装 Hand 的 0.73 kg、附加载荷为零，未计入照片中的 D405/支架。本轮没有根据照片写入猜测参数。详见[负载估算、复核证据与标定步骤](fr3-payload-assessment.md)。

## 修正后真机验证及多姿态辨识停止

用户要求负载标定及六向 10 cm 测试并确认净空后，已通过 +Z 10 mm 试动，实测 +9.747 mm。随后围绕局部 X 完成 ±15° 多姿态运动及三组静态采集；返回途中第 15 个角度段因 K 局部外力矩估计 3.001676 N·m 触发 3 N·m 门限而停止。余下姿态与六向 10 cm 均未启动，未修改负载参数。后续只读状态为 Idle、无错误，程序未清错。相近姿态的读数存在明显方向相关差异，等待现场线缆及接触检查。详见[辨识尝试的完整记录](fr3-payload-assessment.md#后续真机多姿态辨识尝试与停止)。

## 倾斜安装确认及世界竖直方向测试

用户提供的安装 PDF/照片与当前 GET 安装参数一致，确认为表中左臂：roll −0.89334、pitch −0.17455、yaw −0.46335 rad。控制器参数未修改；此前“上移”指基座 +Z，不能当作世界竖直上移。已增加安装方向转换并通过离线测试。

固定朝向、世界竖直上移 5 mm 诊断通过，实测 +4.772 mm。随后向累计 100 mm 扩展时，第一段触发反馈周期检查，停止后的稳定累计竖直位移约 5.281 mm；其余方向未启动。未修改负载或保护阈值。停止后两次 CPU 6 调度诊断最大延迟分别 6.113 ms 和 5.483 ms，均未通过项目候选门槛。当前 Idle、无错误不代表已通过实时控制验收。详见[安装核验、方向转换、负载重分析与停止证据](fr3-payload-assessment.md#安装资料与控制器配置核实后的结果)。
# 2026-10-07：双 D405、1.05 kg 后的 10° / 5 cm 请求

用户要求测试 10° 转动和 5 cm 平移，并对更新后的净空、空夹爪和现场急停确认请求回复“可以，测试吧”。未取得修改质量后手动引导下沉是否消失的明确报告。

此次[检查汇总](../runs/fr3_tabletop_pick/motion-10deg-50mm-20261007T143506Z/summary.json)记录 **没有发送运动命令，实际测试位移 0、转角 0**：

- 最新回读质量约 1.05 kg、附加载荷 0，机械臂 Idle、无当前错误；约 5 秒的 245 帧静止采样中，末端相对首帧最大位置偏差约 0.0072 mm。K 外力约 5.30–5.48 N，K 力矩约 1.945–1.973 N·m。静止稳定不能替代引导或运动验收。
- 夹爪接口读取成功、`is_grasped=false`，但 `max_width=0`、时间为 0，初始化测量状态尚未核实；末端电源接口显示 On。未发送夹爪 homing 或开合命令。
- CPU 6 两次 30 秒调度测试：balanced 最大延迟 139 μs；使用 `powerprofilesctl launch` 临时持有 performance 时为 351 μs。两次均超过项目候选 100 μs 门槛，该门槛不是 Franka 官方限值。此前实际发生过的 FCI 周期异常仍未解决；没有提高门槛来继续动作。临时性能模式已释放，读回恢复为 balanced。
- 已完成仅离线的轨迹数学检查：基座 +Z 平移 5 × 10 mm，随后固定 EE 位置绕 EE 局部 +Z 旋转 4 × 2.5°；没有自动返回。基座 +Z 不宣称为现场竖直方向。中间状态是用于几何检查的合成位姿，未作 IK、整臂碰撞或现场方向验证。所有请求均为 `reviewed=0`，不可直接执行；[离线路径](../runs/fr3_tabletop_pick/motion-10deg-50mm-20261007T143506Z/offline_plan.json)不代表已完成动作。

代码审查另发现现有 `segment_fields()` 自动生成 `reviewed=1`，不能将该值当作现场或实时验收证据；本次没有利用此默认值执行硬件动作。完整负载重心/惯量、引导下沉复验和控制时序仍未通过，`motion_available` 保持 false。

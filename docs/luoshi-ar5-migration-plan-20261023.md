# 洛石 AR-5 双臂迁移计划（2026-10-23）

目标分支：`wzc/luoshi-1023`。FR3 基线：`3f0b7ee`（原分支 `wzc/1016-sim`）。
截止目标：**2026-10-25 周日结束前完成软件交付和可安排的实机验收，10-26 周一开始正式采集。**
本文保留迁移前审计与实施计划；当前实现入口见 [AR-5 操作手册](luoshi-ar5-runbook.md)，夹爪接入见 [AG-165-90 说明](luoshi-ag16590.md)。历史其他工程的运动记录和本轮合成测试均不代表本仓库洛石实机验收。

## 1. 需求整理与交付边界

已有资产：FR3 仿真数据、BC/SAC checkpoint、3D 鼠标遥操作、三视角采集，以及 HIL 的数据导出、训练和接管流程。
目标硬件变为 AR-5 左右双臂，需要把这些能力接到同一套洛石环境和数据契约上。

周一需要可用的完整链路：

1. 设备与坐标检查 → 双臂遥操作 → 完整 episode 自动落盘 → 标注与数据预览。
2. 成功人工 demo → 按回合划分 train/validation/test → BC 或 HIL 初始 demo buffer。
3. checkpoint 兼容性检查 → rollout → 人工接管 → 明确交还 → 保持同一回合和状态连续性。
4. 所有有效在线 transition 写 online replay，人工纠正另写 demo replay；原始日志独立持久化。
5. checkpoint、buffers、数据 manifest 可追溯并能恢复；独立评估不写训练 buffer。

周日前必须完成**双臂软件数据管线**。实机验收需要双臂、夹爪、相机和现场联调窗口；没有这些条件只能交付离线通过及待验证清单，不能宣称真机可用。
完整 AR-5 接触仿真、重新预训练和策略成功率提升是另一条工作线。它们需要推进，但不应阻塞先采集真实 demo。
“rollout 入口可运行”和“策略能自主完成插拔”分别验收。

暂按原插入/拔出任务规划；用户已补充夹爪型号为大寰 **AG-165-90**，代码保留该型号。首个任务、两臂分工、夹爪接线/协议、相机布局和鼠标数量仍待现场配置确认。双臂数据契约按两臂设计，不将单臂测试当作双臂交付。

## 2. 迁移前代码与本机资产审计

| 项目 | 已有证据 | 迁移结论 |
|---|---|---|
| HIL 入口 | [`scripts/hil_preheld.py`](../scripts/hil_preheld.py)：collect/export/bc/learner/actor/evaluate | 流程可复用，硬件选择和模型契约需要扩展 |
| 后端 | [`hil_backend.py`](../serl_robot_infra/usb_insertion/hil_backend.py)：synthetic、FR3 | 本仓库没有洛石后端；不能只更换机器人地址 |
| 环境/契约 | [`hil_contract.py`](../serl_robot_infra/usb_insertion/hil_contract.py)、[`hil_env.py`](../serl_robot_infra/usb_insertion/hil_env.py) | 固定单臂 6D 动作、19D 状态、三相机、20 Hz；live 校验还绑定 libfranka/TCP/夹爪和相机类型 |
| 实验配置 | [`hil_preheld/config.py`](../examples/experiments/hil_preheld/config.py) | `single-arm-fixed-gripper`；不能直接代表双臂 |
| 数据与接管 | [`hil_data.py`](../serl_robot_infra/usb_insertion/hil_data.py)、[`hil_controls.py`](../serl_robot_infra/usb_insertion/hil_controls.py)、[`train_rlpd.py`](../examples/train_rlpd.py) | 已有原子日志、人工标签、接管锁存、回合边界上传/换权重和双 buffer；需扩展每臂来源与执行时序 |
| 鼠标 | [`mouse.py`](../serl_robot_infra/usb_insertion/mouse.py) | 当前只接受一个指定系列两键鼠标，轴映射固定为 `[-y,x,z,-roll,-pitch,-yaw]`；需要坐标映射配置和设备选择 |
| 大范围遥操 | [`fr3_wide_teleop.py`](../scripts/fr3_wide_teleop.py)、[操作手册](1020-fr3-wide-teleop-manual.md) | 有切换启停、平移/旋转隔离和夹爪事件记录经验；与 HIL 固定夹爪契约不是同一入口，不能直接合并数据 |
| 原仿真 | [`scene.py`](../serl_robot_infra/nubelax_sim/scene.py)、[`controller.py`](../serl_robot_infra/nubelax_sim/controller.py) | FR3 模型、关节命名及力矩/阻抗控制绑定；需真实更换模型与控制动态 |
| `dual_usb` | [`dual_usb.py`](../serl_robot_infra/nubelax_sim/dual_usb.py)、[历史报告](reports/sim/usb-dual-20260927/README.md) | 是**一台 FR3 操作 A/B 两个插口**，不是双臂协同仿真 |
| 旧 checkpoint | 本机存在 `runs/usb-bc-improve-20261016/train-full_finetune-001/checkpoints/step_00008000` 和 `runs/usb-bc-sac-20261016/train-001/checkpoints/step_00002533` | 保留作为 FR3 基线；需检查相机、编码器、状态归一化、动作和控制器语义，不能直接作为洛石可执行策略 |

本机还发现独立洛石工程 `~/x.shu/workspace/robot/xcore/xcore/`，只读检查了以下内容：

- `examples/DUAL_ARM_TRAJECTORY.md`、`scripts/dual_arm_trajectory.py`：双臂非实时关节路点/队列控制，有历史小幅实机记录。
- `logs/dual_demo_state_20261023_114309.json` 记录左 `AR5-5_0.7L-W4C1C5`、右 `AR5-5_0.7R-W4C1C5`；控制代码按每臂七轴处理。仍需联调时确认实际机型与控制器版本。
- `example/learning_servo.py`、`learning_trajectory.py`：每臂独立进程、双臂提交确认、反馈检查和联动停止，可作为传输与插值实现参考。
- 该执行器输入是 **N×14 绝对关节角 rad**，不是本仓库的单步 6D 笛卡尔动作。默认提前 80 ms 生效，规划器有接续/减速和时间伸长；提交 ACK 仅表示子进程收到候选计划。
- 现有非实时 MoveAbsJ 示例不能承担每 50 ms 一次的 HIL 动作。长时域 chunk 执行器也不能未经改造直接当作 `env.step()`：会错配动作、生效时刻和 next observation。
- `Downloads` 下有 `xcoresdk_python-v0.7.1.ar_6` 与 `...ar_10`，包括 Python 3.10 的 Linux 扩展；另一工程使用 Python 3.11 的 `xcore` 环境，本仓库使用 Python 3.10 的 `hilserl`。

需要锁定现场实际 SDK 包及哈希、Python ABI、控制器版本。先验证 3.10 的 SDK 加载与子进程边界；若只能使用既有 3.11 工程，通过独立进程协议接入，避免改动训练环境。旧工程源码可以经核实后移植，不能以硬编码个人目录作为交付依赖；SDK 二进制与机器人地址不进入 Git。

官方有独立的 [0.7.x-AR 文档](https://docs.rokae.com/docs/SDK--0-7-x-AR/SDK_Intro/)；[当前通用 Python SDK](https://github.com/RokaeRobot/xCoreSDK-Python) 的兼容要求与之不同。因此按现场 AR 版本核对接口，不直接升级到通用最新包。[AR 专栏](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/%E5%AE%9E%E6%97%B6%E6%A8%A1%E5%BC%8F%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98/cpp_rt_ar_special/)及本地 SDK 类型声明是后续运动学/控制接口核对依据，网页示例不视为现场验收。

## 3. 周一前的实现顺序

### P0-A：先冻结双臂数据和控制契约

拟新增 `luoshi-dual-hil-v1`，与 FR3 的数据、模型和 run 目录隔离。

- 固定左右臂顺序、关节顺序、单位、姿态表示、世界/两基座/TCP/相机变换；原始数据保存双臂 q/dq、TCP 位姿/速度、夹爪反馈，以及可获取的力/力矩和有效性标志。
- 建议第一版策略输出两臂各 6D 的归一化笛卡尔动作，共 12D；明确每步位移/转角尺度。14 维关节目标属于驱动层，不能和策略的 12D 混为一谈。
- 若周一任务含抓取/松开，将左右夹爪动作纳入单独、版本化的动作契约（例如 12+2）；若采用预夹持，夹爪在回合外操作。两种模式不静默混装 checkpoint 或 demo。
- 原始数据尽量完整，训练输入通过固定 schema 选择；不能只把 19D 拼成 38D 就认为足够。双臂相对位姿、关节构型、参考目标/控制器状态和观测有效性需一起审查。
- 无力传感器或无可靠夹爪开度时显式标注缺失，选择不依赖该测量的模型契约；禁止用零值伪装实测反馈。
- 相机优先按 `left_wrist/right_wrist/scene` 语义组织；实际路数、设备类型、ROI、分辨率、内外参和曝光配置写入 manifest。
- 契约哈希覆盖机器人/安装/模型版本、SDK/控制器配置、动作尺度、控制频率、相机、标定、夹爪和任务；运行地址、输出路径不参与任务语义。

完成条件：mock、实机后端和训练的 spaces 一致；错误维度、左右臂交换、旧 FR3 checkpoint、缺失测量与契约不符均在启动运动前拒绝。

### P0-B：建立低延迟双臂驱动和易用遥操

- 提供 `prepare/start/observe/command/hold/stop/close` 边界，启动前完成模型预热和设备准备。`prepare` 只检查/采集；运动使能独立且显式。
- 优先复用已有 ServoJ 的进程隔离、反馈、错误处理经验，增加笛卡尔目标到关节目标的连续 IK 或经核实的笛卡尔伺服接口。分别处理左右运动学、七轴冗余、限位和奇异点，不默认镜像关节。
- 先验证 **20 Hz 策略 + 50 Hz ServoJ** 的候选配置，最终根据实测固定。官方 [`setServoJoint`](https://docs.rokae.com/en/docs/SDK--0-7-x-AR/cpp/cpp_method/#setservojoint) 给出开放调用周期及常规场景 20–33 ms 的建议，这不证明现有主机和两控制器能稳定满足它。
- 使用有界、可抢占的最新命令通道，限制参考目标积累。人工接管时撤销旧策略的待执行目标，进入受限保持/人工控制；不能继续跑完未来 0.8 秒轨迹再接管。
- 区分请求、校验、入队、实际开始下发和反馈；每臂带 command ID、来源、时间、控制 epoch。记录策略动作、人工动作、仲裁/限幅后的输入和伺服轨迹，不能把候选计划 ACK 当作机器人已经执行。
- 高层策略与底层伺服频率不同时，记录每个观测区间内实际生效的命令及子步。若保留提前排程，显式处理控制延迟和待执行参考状态；不能把晚于 next observation 的命令标成该 transition 的已执行动作。
- 任一臂故障、反馈陈旧、进程退出或命令超时触发双臂停止；检查两臂互撞和环境工作空间。保持、正常结束、故障停止与下电拆开，不能照搬旧示例每回合自动下电/重新上电的生命周期。
- 鼠标提供操作者/相机/基座/工具坐标的明确配置、轴交换/反向、灵敏度、连续死区、平移/旋转模式及小幅方向预览；标定后记录映射版本。
- 若只有一个鼠标，先支持选择左/右臂，切换前回中并保持另一臂；若两个鼠标，按设备标识分别绑定两臂。一个鼠标的顺序双臂示教不当作同时双臂示教能力。
- 第一版采用**任一侧请求接管就暂停整对策略**，人工操作选中臂，另一臂保持。交还前回中并显式确认，再用当前观测重新推理；逐臂混合 policy/human 可后续扩展。

完成条件：先左/右单独小幅测试，再双臂保持和切换；实测输入到生效延迟、停止延迟及 p95/p99 时序，确认阈值并保存报告。桌面预览通过不代替现场六轴方向确认。

### P0-C：采集、接管和双 buffer 数据管线

延续原始 episode journal，增加双臂命令/反馈与控制来源，保持逐步原子写入、有界队列和异常中止语义。

| 数据 | 原始 episode | Online buffer | Demo buffer |
|---|---|---|---|
| 独立成功纯人工采集 | 保留全轨迹和标签 | 初始默认不装入 | 仅 train split 装入；validation/test 隔离 |
| 在线 policy 步 | 保留 | 加入 | 不加入 |
| 在线人工接管步及受控保持 | 保留实际双臂动作、每臂来源和 takeover ID | 加入 | 加入人工控制的联合 transition，保持臂显式标记 |
| 在线失败回合 | 保留失败标签 | 有效步保留 | 人工纠正保留；不伪造成功奖励 |
| 手动复位、故障中的未确认动作 | 单独诊断记录 | 不作为正常动作导出 | 不作为成功 demo 导出 |
| 独立评估 | 单独 eval 目录 | 不写入 | 不写入 |

每条记录至少可追溯：session/episode/step、robot/schema/calibration ID、左右 q/dq/TCP、相机帧号与原始时间/主机接收时间、命令及生效区间、policy version/checkpoint hash、左右控制来源、takeover ID、gripper 请求/回执/结果、reward/done/mask、结束原因。

数据校验包括：前后观测连续、时间因果、双臂反馈年龄与偏差、图像重复/缺失、命令来源切换、接管首尾帧、动作被限幅、持久化/上传重复、恢复后的 episode 边界。不能因某一侧晚到就拼出虚假的同时观测。

保存点采用先落盘后确认，恢复按 episode/step ID 去重。当前回合的策略版本固定；参数在回合边界更新。异常退出要报告最后持久化步和最后训练快照，不能承诺未保存的数据或优化器更新已经恢复。

完成条件：collect → inspect → export → BC 小训练 → online policy/human/policy → 两个 buffer 核对 → 停止/重启恢复 → 独立 evaluate，全程用同一双臂 schema 跑通。

### P0-D：统一入口、运行手册和验收报告

本轮已实现的路径：

| 路径 | 职责 |
|---|---|
| `serl_robot_infra/luoshi_env/` | 双臂 contract、驱动适配、mock、遥操和环境；抽取公共采集逻辑时保留 FR3 回归 |
| `examples/experiments/luoshi_dual_hil/config.py` | 双臂 spaces、相机键、网络与训练配置 |
| `configs/luoshi_dual_hil/*.example.json` | 脱敏硬件/标定/任务样例；部署值放 `configs/local/` 或环境变量 |
| `scripts/luoshi_hil.py` | check/teleop/collect/inspect/export/bc/actor/learner/evaluate 的一致入口 |
| `scripts/verify_luoshi_hil.py`、`scripts/soak_luoshi_hil.py`、`tests/test_luoshi_*.py` | 无设备契约与故障测试、完整双臂 synthetic 演练和持续运行 |
| `docs/luoshi-ar5-runbook.md` | 设备准备、坐标方向、采集、接管/交还、标注、训练/恢复、评估、故障处理 |
| `docs/reports/luoshi/implementation-20261023/` | 软件验收摘要；现场报告另存，包含版本、命令、数据计数和日志索引 |

先提供无硬件的 check/mock 命令，明确 live 入口的实际副作用。正式手册只填写已实现并验证过的命令，不把上述规划入口写成当前可运行命令。

## 4. 仿真、旧数据和 checkpoint 怎么处理

| 工作 | 是否需要 | 与周一的关系 |
|---|---|---|
| AR-5 双臂模型/场景 | 需要：左右真实模型、基座相对安装、工具/夹爪、碰撞、工装、相机 | 有模型就启动；缺模型时仍可做数据管线 mock，但不称为物理仿真 |
| 控制器匹配 | 需要：模拟实际 ServoJ/伺服、IK、延迟、限幅及接触表现 | 更换外观模型而保留 FR3 力矩控制不足以验证迁移 |
| 重新生成仿真 demo | 需要：冻结新契约和场景后重新生成 | 不重放 FR3 关节轨迹；旧任务轨迹可作为专家路径参考，再求解并核验 |
| 仿真 HIL 数据 | 需要：双臂接管、交还、失败、恢复与缓冲分流 | 合成故障演练为 P0；真实物理仿真和真人鼠标接管单独验收，脚本专家标记 scripted |
| 旧权重迁移 | 有条件：可评估视觉特征/兼容层初始化 | 新动作头、状态输入、归一化和模型结构需检查/重训；不能只把输出从 6 扩成 12 后加载 |
| 重新预训练/微调 | 若要洛石自主策略，需要针对新配置训练或验证迁移后微调 | 完整仿真预训练不是采集真机 demo 的前置条件；首批真实 demo 可直接进入 BC/HIL |
| 奖励分类器 | 视觉布局变化后需新标签与重新验证 | 周一先复用人工成功/失败标注；不依赖旧 FR3 分类器 |
| rollout 检验 | 必须重做：模型恢复、时序、动作边界、接管和独立任务成功率 | 软件 rollout 为 P0；物理成功率必须有洛石新试次 |
| 说明文档 | 需要洛石专用手册 | 周日交付，FR3 文档保留为历史基线 |

旧仿真 small-CNN BC→SAC 工具与当前三相机 `resnet-pretrained` HIL 入口不同；不能假设旧 BC snapshot 能直接装入后者 SAC。先明确网络和权重转换策略，再讨论预训练收益。

训练顺序建议：新契约/场景 → 新 demo 与失败恢复数据 → BC 基线 → 独立 rollout → HIL 接管数据 → SAC/RLPD 训练 → 冻结 checkpoint 再独立评估。若完整仿真尚未准备好，则从真实 demo 的 BC/HIL 路线起步。
真实首批可暂按 40 条完整成功轨迹（30/5/5）预算，按实际任务难度调整；按完整回合、采集场次和初始条件隔离评估，不能把相邻帧随机分到训练和测试。demo 数量不是成功率保证。

## 5. 周末排期与验收门槛

| 日期 | 主要工作 | 当日可检查的交付 |
|---|---|---|
| 10-23 周五 | 保存 FR3 基线、切分支、资产/接口审计；确认设备和任务，冻结契约草案 | 本计划、现有测试证据、SDK/模型/夹爪/相机缺项表 |
| 10-24 周六上午 | 双臂 schema、mock、SDK 适配与连续命令/反馈；鼠标映射 | 无设备测试；双臂动作/观测一致，旧 checkpoint 拒绝，命令生效可追踪 |
| 10-24 周六下午/晚间 | 数据采集、接管状态机、日志、导出和 buffer；安排硬件联调 | 一条完整采集+接管回合；单臂再双臂保持/小幅运动，六轴方向记录 |
| 10-25 周日上午 | BC/SAC 小训练、模型恢复、两 buffer 对账、故障注入 | 双臂端到端报告；断开一臂、停止推理、鼠标/相机陈旧、写盘失败均有可解释结果 |
| 10-25 周日下午/晚间 | 冻结交付配置、实机 rehearsal、手册、数据预览和独立评估入口 | 一条真 demo 可导出训练；一次 rollout→接管→交还→保存→恢复，硬件未过项明确列出 |
| 10-26 周一 | 正式采 demo，训练首版真实策略，进行可随时接管的 rollout | 版本化数据集、buffer、训练和评估记录 |

周日前的目标验收（未通过的项目不得标为完成）：

- [x] 无设备测试不连接硬件；双臂环境与策略输入输出兼容。
- [ ] 双臂同时采状态，源时间与主机时间可追溯；单侧故障能停止双方（替身测试已通过，实机待验）。
- [ ] 左右六轴方向逐项核对，旋转围绕正确 TCP；切换臂时无意外动作。
- [x] 连续 30 分钟 mock 流程，180 回合、36,000 条 online、15,480 条 correction、3,600 次接管；时序及成对提交核对通过。
- [ ] 至少 10 分钟现场采集/保持记录，包含真实 RGB/深度带宽与反馈时序。
- [x] 成功、失败、中止合成回合分别通过保存/导出规则；预览相机、动作和来源一致。
- [x] 至少 20 次无设备接管/交还测试，旧策略目标失效，人工保持不会自动交还。
- [x] 合成 online/demo 数量与每步来源精确对应；训练 transition 可回溯到原始记录。
- [x] 模型、buffer、manifest 的软件中断恢复已演练，无重复入库或跨回合拼接。
- [x] 独立 evaluate 标记 assisted，接管成功不计为自主成功；评估数据不污染训练。
- [ ] 真机小规模 rehearsal 完成，操作手册中的命令在冻结配置上验证。

如果硬件或资料到周末仍不可用，交付双臂 mock/训练/存储链路和明确的现场待验项；周一先做硬件接入验收。若真实双臂时序未通过，单臂诊断可以继续，但不把它记为双臂验收。若策略尚不可用，先采人工 demo 并训练本机型基线，不用不兼容 FR3 权重凑 rollout。

## 6. 优先需要补齐的信息

本机已有 AR SDK 和双臂控制代码，无需从零寻找控制入口。还需要确定：

1. 周一任务及双臂角色：一臂持工件另一臂插拔，还是两臂都要主动运动；是否包含回合内抓取/释放。
2. 夹爪已明确为 AG-165-90；还需精确型号/固件的协议依据、通信接线、反馈，以及力传感器和相机数量/安装位置。
3. 一个还是两个 3D 鼠标，操作者站位与期望“向前/向左”的坐标方向。
4. 现场控制器版本、使用 `.ar_6` 还是 `.ar_10` 的依据；两路实时通信、许可证/模式是否可用。
5. 左右臂 URDF/MJCF/CAD/惯量与关节定义、基座间变换、TCP/负载和工装尺寸；本轮限定目录检索未发现 AR 模型，不等于本机一定没有。
6. 周六或周日可用的现场联调时段。若只能周一接触设备，计划中的真机验收日期必须相应后移。

## 7. 实施前 FR3 基线验证

- 使用 `hilserl` 的 Python 3.10.21，`test_hil_preheld.py`、`test_fr3_usb_acquisition.py`、`test_policy_contract.py` 共 **55 项通过**。
- 重新执行 `scripts/verify_hil_preheld.py --training` 通过：合成采集/导出、真实 BC 2 次更新、SAC learner 3 次更新、24 条 online transition、9 条人工纠正、1 次策略参数更新；[结果摘要](reports/luoshi/baseline-20261023/hil-smoke.json)。这验证的是既有单臂 HIL 软件基线，合成成功标签不代表学会任务，更不是洛石双臂验收。
- `compileall` 检查 `serl_launcher`、`serl_robot_infra`、`examples`、`scripts`、`tests` 通过；缓存输出到临时目录。
- FR3 基线源码/配置/文档补丁空白检查通过；完整检查中三个既有生成 SVG 有行尾空格，保留原图未做无关重排。
- 上述结果对应基线保存、审计与计划阶段；后续已实现 AR-5 HIL 后端和完整无设备数据链路。本轮未连接、使能或移动机器人。

提交包含既有源码、配置样例、文档和验证记录；取消跟踪 28 个 Python 缓存并保留本地文件。已有 `runs/` 数据、checkpoint、本地配置、SDK、MuJoCo 编译模型和文档构建临时目录保留本地并忽略。Git 提交不等于这些训练资产已获得独立备份，迁移工作中需另外建立资产清单和备份。

本轮完整演练目录：`runs/hil_preheld/verification-20261023-luoshi-baseline/`，包含 `report.json`、collect/export/bc/learner/actor 日志与本次合成数据和 checkpoint。可用新的 output 目录重跑：

```bash
PYTHONDONTWRITEBYTECODE=1 "$HOME/miniforge3/envs/hilserl/bin/python" \
  scripts/verify_hil_preheld.py \
  --output runs/hil_preheld/verification-luoshi-baseline-new --training
```

## 8. 实施交付状态

双臂实现采用 **12 维 Cartesian delta 动作、105 维状态、20 Hz 策略、50 Hz ServoJ**。105 维包括每臂 q/dq、实测和参考 TCP、夹爪位置有效反馈、关节参考及其速度，以及两 TCP 相对位姿；把滤波器内部状态纳入观测，避免遗漏影响下一步执行的控制状态。

已提供统一 CLI、单/双鼠标映射、整对策略接管与显式交还、回合日志、AG-165-90 回合外操作事件、整回合数据划分、BC/SAC 训练与恢复、两个 buffer 的成对提交及独立评估。恢复按 online/correction 两路各自编号，从同一提交快照加载并补传未确认样本。新旧机器人数据与 checkpoint 不混用。

现场启动仍需要精确 AG-165-90 协议依据、实际接线、SDK/控制器匹配、左右安装/TCP/工作区标定、相机与鼠标绑定和真实方向/停止检查。当前直接夹爪接口是两路独立主机串口；末端 RS485 网关或共享总线未实现。当前是预夹持动作契约，回合内抓取/释放需要升级契约和数据/模型。

真实 AR-5 物理仿真、物理仿真 demo/HIL 数据和有任务能力的预训练权重尚未生成。synthetic 演练仅检验软件链路。没有硬件、几何和标定资料时，不能把这些项目勾选完成。最终软件验收摘要与现场缺项见 [实施报告](reports/luoshi/implementation-20261023/README.md)。

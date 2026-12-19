# 预夹持 USB 的视觉策略仿真

2026-09-27 单母口模型：独立 16/20 成功、遮黑图像 0/20，三轮插拔演示见
[单母口结果](reports/sim/usb-20260927/README.md)。
新增 A 竖直/B 水平双母口：连续 20 轮、40 次插入和拔出全部成功，
见[双母口结果与录像](reports/sim/usb-dual-20260927/README.md)。
USB A/B 的 P5 在线训练工程验收已通过；P6 真人输入/训练链路审计通过，插入技能尚未通过。
实际键盘体验较难，已新增默认鼠标拖动目标模式和可缩放大窗口。
见[在线训练与接管报告](reports/sim/usb-online-20260927/README.md)。

场景为 FR3 夹爪已经固定夹住 USB-A 公头，向桌面母口插入；无需抓取。
`configs/sim_usb_insertion.json` 定义独立 USB 任务，圆柱插孔配置保持冻结。
连接器采用矩形实体碰撞包络，表示机械插拔；不模拟内部弹片、电气连通或柔性线缆。

策略沿用本仓库当前 MuJoCo 默认相机：`wrist_1` 随末端运动，`wrist_2` 固定全景，
均为 128×128 RGB、20 Hz，安装位置、视场角和裁剪配置与 `sim_p2_l1.json` 相同。
策略输入为这两路图像及 19 维机器人状态，输出六维末端位姿增量。
窗口中的连接器放大视角仅供观察，不进入模型。

母口 XY 随机范围为 ±3 mm；机械臂起点 XY 独立随机范围为 ±2 mm。
母口坐标仅供示范专家、奖励和评估使用，不包含在策略输入中。
因此不能将此任务的模型替换为 P4 圆柱模型或 P5 SAC 工程验收模型。

USB 成功要求插深至少 8.5 mm、横向误差不超过 0.35 mm、倾斜和轴向角误差各不超过
1°，且连续保持 0.2 秒。任务按矩形公头与母口截面检测几何合法性。
力、关节和工作区保护沿用现有物理控制器。10 N 是逐物理子步的终止阈值，并非峰值力硬限幅。

## 采集和训练

以下命令在仓库根目录、Python 3.10 `hilserl` 环境运行：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/collect_usb_demos.py --episodes 160 --output runs/usb/data-new
JAX_PLATFORMS=cuda python examples/train_bc.py --exp_name=usb_sim \
  --demo_path=runs/usb/data-new/bc_train.pkl \
  --validation_path=runs/usb/data-new/bc_validation.pkl \
  --bc_checkpoint_path=runs/usb/bc-new --seed=0 --train_steps=30000 \
  --batch_size=64 --validation_period=3000 --checkpoint_period=15000 \
  --normalize_proprioception --bc_loss=mse --dropout_rate=0 \
  --decay_steps=30000 --debug
```

采集器用几何专家生成训练标签，所有运动均经过正常的力矩控制和物理步进。
训练/验证/测试按完整 episode 切分，比例 80%/10%/10%；保存原始图像、动作和终止记录。
训练调用原有 BC agent，并使用可训练的 `small-cnn` 编码器保留更细的 16×16 空间特征，
以验证集动作 MSE 选择 checkpoint。该编码器从本次 USB 示范学习，不加载圆柱策略权重。
USB 配置关闭随机图像裁剪，以保留默认相机的像素标定；其它实验仍使用原来的图像增强。
训练目录中 `report.json` 的 `best_checkpoint` 给出所选模型。
这条流程训练的是 USB 专用模仿学习策略，不是 P5 SAC 的延续。

## 观看模型插入和拔出

```bash
JAX_PLATFORMS=cuda python scripts/run_usb_policy.py \
  --checkpoint <best_checkpoint> --run-dir runs/usb/window-new \
  --episodes 3 --withdraw --keep-open
```

窗口初始暂停，按 Space 开始或暂停，Esc 保存并退出；失焦自动暂停。
`--autoplay` 可启动后立即运行。上方显示机械臂和连接器近景，下方显示真实策略输入。
插入动作由 BC 模型逐帧生成，无脚本纠正或失败后专家兜底。
插入成功后，可选的拔出阶段根据测得的机器人位姿反馈抬升 35 mm；该阶段明确标为位置控制，
不计入模型插入成功率。每轮拔出完成后才复位开始下个独立 episode。

输出包括视频、首回合窗口截图、逐步推理动作和输入摘要、终止原因、插入深度及接触力。
`--headless` 可无窗口评估；`--blackout-images` 将两路模型图像输入全部置零，用作视觉依赖对照。
评估入口拒绝训练数据中出现过的 episode seed，并校验模型、任务配置和数据清单哈希。

```bash
JAX_PLATFORMS=cuda python scripts/run_usb_policy.py \
  --checkpoint <best_checkpoint> --run-dir runs/usb/eval-new \
  --headless --episodes 20 --seed-base 240000000
```

已有 `scripts/demo_usb_sim.py` 仍是已知坐标的脚本插拔演示；视觉模型演示使用
`scripts/run_usb_policy.py`，两者的结果应分别记录。

## A/B 连续 20 轮插拔

`configs/sim_usb_dual.json` 保留 A 在原坐标 `[0.50, 0, 0.20]`、开口朝上；
增加 B 于 `[0.50, -0.13, 0.25]`，开口朝 `-Y`，要求末端转动 90°后沿 `+Y` 水平插入。
两处母口始终同时存在，策略相机仍为默认的两路 128×128 RGB。
右侧 A/B 放大视角只用于展示。

一轮为 **A 插入 → A 拔出 → 转向 B → B 插入 → B 拔出 → 返回 A**。
20 轮共 40 次插入和 40 次拔出；仅启动时初始化一次，轮次和站点切换不复位。
拔出后公头至少离开当前母口 25 mm，转场先抬高，再转动和移动到下一处预备位。
所有运动经过现有力矩控制器和 1 ms 物理步进，保留碰撞、力、工作区与关节保护。
转场时切换站点对应的关节零空间参考，使肘部姿态接近该站点的训练示范；参考值在独立的
MuJoCo 临时数据中规划，只通过控制器施加力矩，不写入运行中机械臂的关节位置。
任何插入或转场失败都会停止并保存失败记录，不自动跳过、复位重试或用专家纠正。

A/B 各用一套在双母口场景训练的 USB BC 策略。模型输入为相机图像和机器人状态，
不含母口真值坐标；站点选择按 A/B 顺序执行。转场和拔出使用已知工位预备位及位姿反馈。
这是固定工位循环演示，不表示模型能在任意位置搜索 USB 母口。

分别采集、训练 A/B；采集器的 `--port` 会使用双母口场景：

```bash
python scripts/collect_usb_demos.py --port A --episodes 120 --seed-base 310000000 \
  --output runs/usb-dual/data-a-new
python scripts/collect_usb_demos.py --port B --episodes 120 --seed-base 320000000 \
  --output runs/usb-dual/data-b-new
```

训练命令沿用上文，将 `--exp_name` 分别设为 `usb_dual_a`、`usb_dual_b`，
数据路径和输出目录分别指向对应站点。双母口采集时母口局部 XY 与机械臂起点局部 XY
分别独立随机 ±1 mm，姿态随机 ±0.01 rad；正式循环使用用户要求的固定位置。

```bash
JAX_PLATFORMS=cuda python scripts/run_dual_usb.py \
  --checkpoint-a <A 的 best_checkpoint> --checkpoint-b <B 的 best_checkpoint> \
  --run-dir runs/usb-dual/window-new --cycles 20 --autoplay --keep-open
```

Space 暂停/继续，Esc 停止并保存。默认失焦暂停；加 `--background` 可允许自动演示在失焦时继续。
`--speed 4` 加快窗口播放，物理步长和动作频率不变；保存的视频仍为 20 fps。
输出 `report.json`、逐步关节/动作/推理输入摘要 `trajectory.jsonl`、录像和 A/B 成功截图。
报告把成功插入与拔出次数、完整轮数、初始化次数及失败原因分别记录。
`--expert --headless --no-video` 仅用于明确标注的脚本物理预检，不是学习策略验收。

## USB P5 在线训练与 P6 真人纠正

实验 `usb_dual_online` 使用同一双母口物理配置、默认相机和六维动作。
它训练一套共享的 SAC/RLPD 策略，初始示范只合并 A/B 数据集的训练集，不混入验证或测试集。
SAC 使用项目原有的预训练 ResNet 图像编码器；不导入上面两套 BC 的权重。
P5 验证真实物理采样、模型更新、参数同步、保存与恢复，并不表示 SAC 已达到 BC 演示的插入成功率。
P5 的自动专家纠正明确标为 `scripted`，不能算真人接管。

训练每回合在 A 或 B 的插入预备位初始化，按回合交替站点，B 自动采用水平插入起始姿态。
这是插入技能训练；连续 20 轮的转场和拔出仍使用上节的演示入口。
策略输入不包含母口真值坐标；几何真值仅供自动示范、奖励和验收。
没有真机也能完成这里的 P5/P6 仿真验收，实机迁移须另行验证。

```bash
conda activate hilserl
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/prepare_usb_online_data.py \
  --data-a runs/usb-dual-20260927/data-a-001 \
  --data-b runs/usb-dual-20260927/data-b-001 \
  --output runs/usb-online/data-ab-new
python scripts/reproduce_sim.py --exp-name usb_dual_online \
  --demo-path runs/usb-online/data-ab-new/bc_train.pkl \
  --run-dir runs/usb-online/p5-new --reset-seed-base 510000000 \
  --actor-steps 10000 --learner-iterations 1000 --min-wall-seconds 300
JAX_PLATFORMS=cpu python scripts/audit_sim_online.py --run-dir runs/usb-online/p5-new
```

所有输出目录必须是新目录。断点恢复使用 `--resume-from <上次运行目录>`，
`--actor-steps` 和 `--learner-iterations` 是累计目标，需大于已提交计数；
保持相同数据、种子和冻结训练参数。恢复完整模型、优化器、随机状态和两类回放数据，
丢弃未确认尾部，并开启新物理回合，不声称恢复中途接触状态。

### 打开真实接管窗口

本次 P5 运行完成后，可在图形桌面的终端中执行：

```bash
conda activate hilserl
python scripts/run_usb_keyboard.py \
  --resume-from runs/usb-online-20260927/acceptance-001
```

启动器默认使用鼠标目标模式；加 `--keyboard-mode hold` 可使用原键盘模式。
自动继承父运行的数据和训练参数，追加最多 2,000 个动作、200 轮更新，
每次生成新的时间戳目录；可以用 `--run-dir` 指定新目录。
窗口默认 1920×1080，可自由拉伸、最大化，控件随窗口缩放。
加载模型可能需要约一分钟。鼠标模式默认 READY，可直接拖动；无输入时不运动。
若显示 PAUSED（例如窗口失焦），点击 RUN 或按 Space 恢复。
窗口底部两幅 RGB 是策略输入，右侧 A/B 特写只用于观察。

#### 鼠标操作（默认）

1. 在 **XY | COARSE 30mm** 方框拖动橙色十字，调整连接器的两个横向坐标；白点表示当前位置。
2. 在 **DEPTH** 滑条拖动橙色圆点，控制第三个位置坐标，即沿母口轴线推进/退回。
   A/B 使用相同手势，向下是推进。两者合起来就是末端的三维位置控制。
3. READY 时边拖边跟随，松开后继续到达最后目标并停住。PAUSED 时拖动只预览，须点击 RUN 执行。
   方框上方的 **COARSE / FINE** 可切换粗调（±30 mm）与精调（±3 mm）；切换以当前目标为中心，不移动机械臂。
4. **PAUSE** 随时暂停；**NEXT / RESET** 保存当前尾部并进入下一回合。
   成功、失败或超时后停在当前画面，必须点击 NEXT 才换场景；保存点不再重置正在进行的鼠标回合。
   点击 **USE SAC** 后仍保持暂停，需再点 RUN 才运行模型；**USE MOUSE** 切回鼠标。
5. Esc 或关闭窗口保存退出。窗口失焦自动暂停，返回后需明确点击 RUN。

默认 `--mouse-scene offset` 是人工练习初始分布：公头横向偏离约 12～18 mm，另一个横向轴偏离 8～12 mm，
需要实际移动对准；上限延长为每回合 1,200 个物理动作（约 120 秒有效慢放操作时间）。
这些运行覆盖值写入 `config.json`，每次起点参数写入 `episodes.jsonl`，不是原 P5 的固定验收起点。
`--mouse-scene original` 可恢复原 ±1 mm 起点和 220 步回合预算。
默认策略相机、动作语义和物理保护不变；该练习数据继续明确按人工目标动作记录。

先横向对齐，再逐步推进。DEPTH 的数字是相对回合起点的推进量，
约 20 mm 到达开口附近、约 29 mm 对应完整插入目标；以窗口的实际 Depth 和 success 为准。
可以先横向移动，在近景里检查对齐后再向前推进；尚未对齐时不要直接推进到母口平面。
粗调的推进范围为 −25～50 mm，精调为当前目标附近 ±5 mm；机械臂保持该回合的起始姿态。
窗口显示当前 XYZ、目标 XYZ 及到目标的剩余距离，单位均为毫米，可直接确认动作是否生效。
橙色球标记目标公头尖端，仅出现在观察视图，不进入模型相机。

鼠标指定目标后，动作由位姿反馈生成，明确记录为 `glfw_mouse` 与
`human_target_pose_feedback`；不声称这是模型推理动作，也不自动吸附母口。
只使用该工位固定朝向转换操作轴，不读取母口随机真值来自动对准。
控制界面以约 10 Hz 慢放方便观察，物理动作仍按原 20 Hz 契约执行。
一次拖动及其后续跟随算一段人工指令，含到位后的短暂稳定过程；每次实时目标更新都有事件记录，
不会把每个反馈动作算一段。暂停和切出窗口仍会中断当前段。

#### 原键盘模式

| 操作 | 真实键盘按键 |
| --- | --- |
| 开始 / 暂停 | Space |
| 临时接管 | 按住 Shift，同时按下列运动键；松开即交还模型 |
| 世界坐标 X+ / X− | W / S |
| 世界坐标 Y+ / Y− | A / D |
| 世界坐标 Z+ / Z− | R / F |
| 绕 X / Y / Z 正反旋转 | I/K、J/L、U/O，均需同时按 Shift |
| A 母口竖直插入 / 退出 | Shift+F / Shift+R |
| B 母口水平插入 / 退出 | Shift+A / Shift+D |
| 重置并进入下一回合 | 先 Space 暂停，再 Backspace |
| 保存并退出 | Esc |

方向按世界坐标定义，不是屏幕的上下左右。看窗口的 `TARGET A/B` 判断当前目标。
接管时显示 `HUMAN`；释放后显示 `SAC POLICY`。刚开始的 SAC 可能偏离目标：
短按调整横向和姿态，对齐后沿当前母口插入方向推进；卡住时先退回再对齐。
成功、失败或每 1,000 步保存点会进入下一回合并暂停，再按 Space 继续。
切到其它应用会自动暂停并清除按键；切回后需要重新按 Space 和运动键。

一次“按住 Shift＋有效方向键 → 松开”算一段实际纠正，连续按住只算一段。
建议在 A、B 各做约 10 段有意义的纠正，每段约 0.5–1 秒，松开后留一些时间给模型运行。
验收要求至少 20 段真实纠正、覆盖两处母口，并验证新参数已回传执行端；
仅快速点按凑数后退出可能尚无足够采样来验证模型更新。首次建议操作约 1–2 分钟有效运动时间。
窗口显示总段数及 A/B 段数，暂停和加载时间不计入有效运动。

Esc 后等待终端完成保存与自动审计。输出包括 `keyboard.mp4`、`keyboard_events.jsonl`、
`keyboard_buffer_audit.json`、`audit.json`、`keyboard_audit.json` 和完整恢复点。
自动核对事件、执行动作、录像帧及两类缓冲区中的图像/动作。
只有 `keyboard_audit.json` 的 `human_acceptance` 为 `passed` 才算 P6 真人验收完成。
日常鼠标练习默认核对动作/录像/缓冲区，不强迫每次都凑够 20 段；
需要单次正式门槛时，给启动器加 `--require-human-audit`。
如果提前退出而未通过，数据仍已保存；可从该会话目录继续训练。
真人段数按单次会话独立验收，不把旧自动专家或合成键盘记录计入。

`--keyboard-test` 仅用于工程测试，所有记录带 `synthetic=true`，永远不能通过真人验收，
也不能作为真实键盘会话的恢复父目录。P5 到真人 P6 的干预模式变化只有显式
`--handoff-to-keyboard` 才允许；上述键盘启动器会自动添加这个标志。

## P7a：关闭接管后的独立评估

2026-09-27 的 USB A/B 单种子评估使用相同的 100 个新场景（A/B 各 50），
比较随机、特权专家、共享 BC、无纠正 SAC、脚本纠正训练后的 SAC、人工作业后 SAC，
以及原分孔 BC 参考。所有模型测试关闭人工和脚本接管，成功按物理判据记录。

操作、选择规则及统计口径见 [P7 评估说明](usb-p7-evaluation.md)；
结果和录像索引见 [P7a 报告](reports/sim/usb-p7-20260927/README.md)。
本轮按用户要求止于 P7a，不启动 P7b 三种子长训练。

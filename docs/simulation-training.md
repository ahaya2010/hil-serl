# 仿真离线训练（P4）

使用 P0 的 Python 3.10 `hilserl` 环境，仓库根目录执行。新入口要求显式数据路径，不会扫描当前目录的 `demo_data` / `classifier_data`。GPU 训练时设置：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

## BC

```bash
python examples/train_bc.py --exp_name=nubelax_sim --seed=0 --train_steps=1000 \
  --demo_path=runs/p3/data-001/bc_train.pkl \
  --validation_path=runs/p3/data-001/bc_validation.pkl \
  --bc_checkpoint_path=runs/sim/bc-smoke-new --debug
python examples/train_bc.py --exp_name=nubelax_sim --seed=0 --train_steps=10000 \
  --validation_period=500 --demo_path=runs/p3/data-001/bc_train.pkl \
  --validation_path=runs/p3/data-001/bc_validation.pkl \
  --resume_from=runs/sim/bc-smoke-new/checkpoints/step_00001000 \
  --bc_checkpoint_path=runs/sim/bc-candidate-new --debug
```

`train_steps` 是恢复后的累计 optimizer update 目标，不是新增次数。上例第二段实际更新 9000 次。仍调用原 `make_bc_agent` / `BCAgent.update`：ResNet-10 预训练编码器、proprio 输入、原数据增强/dropout 和高斯策略损失不变。保留有效零动作，只按可选 `valid=False` 排除无效记录；删除中间记录时切开 replay 片段，防止图像错接，原物理 bootstrap mask 保留。

训练集与验证集如来自 P3，会检查清单、文件哈希、split 名及 episode 不重叠。报告归一化六轴 action 的逐轴 RMSE、平均 MSE/MAE；验证集不用数据增强，按完整集计算。验证误差改善或达到 checkpoint 周期时保存，最后一次 update 必定保存，不再用末尾若干步的间隔检查点代替最终状态。

输出目录必须新建。`--debug` 禁用 W&B；本机验收不发送远程日志。默认 batch size 64，可通过 `--batch_size` 覆盖，恢复时要求一致。

## 完整 checkpoint 与恢复

`checkpoints/step_XXXXXXXX/` 包含 `state.msgpack` 和 `metadata.json`。Flax 序列化保存参数、优化器动量、step，BC 还保存模型 RNG；元数据保存数据采样 RNG、分类器增强 RNG、配置及数据哈希。先写临时目录，再原子发布，不覆盖已有快照。恢复必须给出确切目录，丢失/哈希不符/配置不符直接报错。

这套 P4 完整状态格式由 `offline_training.restore_snapshot` 读取；不能把目录直接当作旧 `flax.training.checkpoints` 格式。原网络/优化器不变，原 Stage 1/2 checkpoint 逻辑也未修改。BC 权重不自动转换或恢复为 SAC。

每次训练结束验证完整状态逐项相等、恢复预测一致，并对原/恢复状态各做一次相同输入的克隆更新，确认结果一致且参数改变。这两次验证更新单独记数，不计入保存模型的训练 step。GPU 不同进程重新编译后，浮点归约可能有极小误差；不要将跨进程指标小数的最后几位差异误认作状态丢失。

## BC 独立 rollout

```bash
python scripts/evaluate_sim.py --checkpoint <selected-step-directory> \
  --seed-manifest <json-with-seeds-list> --demo-dataset runs/p3/data-001 \
  --classifier-dataset <classifier-dataset-directory> --run-dir runs/sim/bc-eval-new
```

seed JSON 格式为 `{"seeds":[...]}`。入口拒绝与指定数据集的采集、预检及预留最终评估 seed 重叠。使用确定性分布 mode，动作由环境原规则限幅；统计命令限幅数、成功率、终止类型、深度和峰值接触力，前两条轨迹保存真实观测视频。评估固定采用 oracle 成功/失败/终止，异常单列并返回非零，不能从分母中静默删除。

checkpoint 按离线 validation MSE 选择；独立 rollout 用于报告任务表现，loss 降低不等于能插入。P4 的 20-seed 工程评估不替代 P7 的正式独立评估。

## 奖励分类器

按计划另采独立数据，至少 300 成功 / 100 失败。P3 的 60 个成功终帧不能复用来冒充这批独立正例：

```bash
python scripts/collect_sim_demos.py --exp-name nubelax_sim --provider scripted \
  --dataset classifier --negative-mode near-miss --successes 300 --failures 100 \
  --max-attempts 2000 --seed 1042 --output runs/sim/classifier-data-new
python examples/train_reward_classifier.py --exp_name=nubelax_sim \
  --data_manifest=runs/sim/classifier-data-new/classifier_manifest.json \
  --checkpoint_path=runs/sim/classifier-smoke-new --batch_size=64 --num_epochs=150
python examples/train_reward_classifier.py --exp_name=nubelax_sim \
  --data_manifest=runs/sim/classifier-data-new/classifier_manifest.json \
  --resume_from=runs/sim/classifier-smoke-new/checkpoints/step_00000150 \
  --checkpoint_path=runs/sim/classifier-final-new --batch_size=64 \
  --num_epochs=1000 --validation_period=100 --evaluate_test
```

`num_epochs` 沿用旧参数名，但实际含义是累计 batch update；不是遍历数据集的 epoch。训练复用原 `create_classifier`，Adam 1e-4、双 RGB 输入、随机裁剪和 sigmoid BCE，正负样本各半。不把状态/几何/时间等特权信息输入分类器。

标签严格对应当前图像观测，成功终帧为正，之前保持尚未完成的帧仍为负。训练负样本取每回合十个等间隔帧及末尾 21 帧（去重），覆盖接近、浅插及近成功；所有正终帧保留。要求训练集至少 200 个独立正状态和 1000 个真实负状态。validation/test 使用各自完整轨迹的所有帧，保留自然类别比例。

以 validation balanced BCE 选择 checkpoint，再仅用 validation 概率选择阈值：优先满足 precision ≥98% 且 recall ≥90% 的阈值，否则选择最大 F1 作为诊断阈值，并明确记为未达标。`selection.json` 在读取 test 前落盘，`--evaluate_test` 才进行一次测试报告；禁止用测试结果继续调阈值。输出混淆矩阵、样本数、误报 frame/episode、按 episode 重采样的 95% 区间和原始预测。`status=passed` 表示训练/恢复流程成功；能否用于 learned reward 由单独的 `learned_reward_ready` 判断。

单帧 RGB 不显式包含保持时长与力历史。`observability.json` 对照训练集成功终帧与前一负帧的像素差及保持时间；这项诊断揭示输入限制，不改变原标签以提高分数，也不保证图像分类器能替代物理安全/时序判据。

## 奖励模式

`TrainConfig.get_environment(reward_mode='oracle')` 继续使用物理真值奖励。只有明确传入 `reward_mode='classifier', classifier_checkpoint=<classifier-run-dir>` 才加载冻结的视觉模型；缺失模型、实验不兼容、哈希变化或验证/测试门槛未通过均报错，不静默退回 oracle。spec-only 路径仍不加载模型或设备。

分类器模式每回合首次预测过阈值给一次 reward=1，此后不给重复奖励；物理 `terminated/truncated/succeed` 完全保留。info 另存 oracle_reward、模型哈希、阈值、概率、预测成功及与物理成功的分歧。即使出现视觉假阳性，也不能靠它提前结束环境或增加真值成功率。门槛未通过时保持显式 oracle 模式，后续若要扩大观察历史或改变成功标签，必须发布独立配置并重新评估。

## P4 修复配置：精细动作与真实时间历史

2026-09-20 的修复变体及独立评估见 [修复报告](reports/sim/p4-fix-20260920/README.md)。上面的默认参数保留原始基线；新 BC 使用周期角度编码、仅由训练数据拟合的状态归一化、确定性动作 MSE、零 dropout，以及末段衰减学习率。策略的公开输入仍为两路 RGB 和 19 维状态，输出仍为六维动作。

```bash
python examples/train_bc.py --exp_name=nubelax_sim --train_steps=20000 \
  --demo_path=runs/p4/classifier-data-001/bc_train.pkl \
  --validation_path=runs/p4/classifier-data-001/bc_validation.pkl \
  --bc_checkpoint_path=runs/sim/bc-fixed-new --batch_size=64 \
  --validation_period=2000 --checkpoint_period=10000 \
  --normalize_proprioception --bc_loss=mse --dropout_rate=0 --decay_steps=20000 --debug
```

该 MSE 变体按确定性的 distribution mode 评估；均值监督没有校准随机采样的标准差。归一化的均值/尺度、损失、dropout 与学习率计划都写入 checkpoint，评估入口从元数据重建。

当前奖励候选采用 `rgb-proprio-controller-history-v4`：当前双 RGB，加最近 0.2 秒的五个等间隔机器人状态。状态来自 MuJoCo 1 kHz 控制步的实际读数，按时间戳精确查找；reset 时清空缓存。20 Hz 观测间插值仍会混淆 198/199 ms 与完整 200 ms 保持，因此先前 `v3` 模型的合格标记已撤回。网络输入为图像与已测机器人状态，任务几何、`succeed`、`done`、保持计时器只用于标签和审计。

数据制作分两步：对原始命令重放并校验观测、时间戳、成功和终止原因完全一致，保存实测历史 sidecar；再从成功训练 episode 采集保持 198/199 ms 的真实图像及历史状态作为负例。每条成功 episode 仍只有一个正帧，验证集和测试集不追加采样、不改变标签。脚本支持分片；所有分片完成后用相同参数加 `--finalize` 汇总。`--hard-negatives --splits=train` 只处理训练成功轨迹，汇总时保留其余训练与验证记录。

```bash
python scripts/enrich_classifier_history.py \
  --source runs/p4-fix/classifier-controller-data-001 \
  --output runs/sim/controller-boundaries-new --splits train \
  --hard-negatives --shards 4 --shard 0
# 分别完成 shard 0～3，再用相同参数加 --finalize。
python examples/train_reward_classifier.py --exp_name=nubelax_sim \
  --data_manifest=runs/p4-fix/controller-boundaries-001/classifier_manifest.json \
  --checkpoint_path=runs/sim/classifier-fixed-new --num_epochs=10000 \
  --batch_size=64 --validation_period=1000 --state_history=5 \
  --history_period_s=.05 --history_source=controller_1khz \
  --normalize_per_lag --proprio_position_scale=.00001 \
  --classifier_dropout=0 --decay_steps=10000 --prefer_quality_gate
```

每个历史时刻的归一化统计量只由训练正样本拟合。`--prefer_quality_gate` 先选择验证门槛通过的 checkpoint，再比较 balanced BCE；脚本和 BC 两组分别检查门槛。进一步校准仍只使用同一份声明的验证集：`precision_first` 先最大化精确率，再最大化召回率，并要求各组验证召回率至少 95%。最终验收门槛保持 precision ≥98%、recall ≥90%。

```bash
python scripts/calibrate_sim_classifier.py --checkpoint <selected-step-directory> \
  --data-manifest runs/p4-fix/controller-boundaries-001/classifier_manifest.json \
  --use-declared-splits --threshold-policy precision_first \
  --run-dir runs/sim/classifier-candidate-new
python scripts/evaluate_sim.py --checkpoint <selected-bc-step-directory> \
  --demo-dataset runs/p4/classifier-data-001 \
  --classifier-dataset runs/p4-fix/controller-boundaries-001 \
  --classifier-run runs/sim/classifier-candidate-new --evaluate-classifier-candidate \
  --seed-manifest <fresh-seeds.json> --run-dir runs/sim/joint-eval-new
python scripts/evaluate_frozen_classifier.py \
  --candidate-run runs/sim/classifier-candidate-new \
  --data-manifest runs/p4-fix/fresh-controller-test-001/classifier_manifest.json \
  --integration-report runs/sim/joint-eval-new/report.json \
  --run-dir runs/sim/classifier-qualification-new
```

`--evaluate-classifier-candidate` 仅允许在实际 MuJoCo 环境内评估尚未合格的冻结模型；它不授予运行时使用资格。最终入口核对模型/阈值一致、数据/种子隔离、分片混淆矩阵账目，评估未见脚本测试集；只有脚本测试和闭环奖励均达标才设置 `learned_reward_ready=true`。分片联合评估可重复传入 `--integration-report`。独立报告的 `status=passed` 仅表示程序运行完成，是否质量达标必须查看 `quality_gate` 和 `learned_reward_ready`。

联合评估的物理成功和终止条件仍来自原任务判据，分类器只提供一次性奖励及逐帧预测审计。默认环境继续采用显式 oracle 奖励，最终结论及模型目录见修复报告。

## P5：MuJoCo 在线 RLPD 与恢复

使用原训练入口的 `--sim_run_config` 分支。完整 P5 记录见 [在线闭环报告](reports/sim/p5-20260923/README.md)。编排器先启动 learner、等待初始化成功，再启动 MuJoCo actor；预算中 actor 指环境 transition，learner 指外层循环，优化器步数为外层循环的两倍。

```bash
HILSERL_PYTHON="$HOME/miniforge3/envs/hilserl/bin/python" \
  bash scripts/reproduce_sim.sh --phase rl-smoke --exp-name nubelax_sim \
  --demo-path runs/p3/data-001/bc_train.pkl --reward-mode oracle \
  --intervention scripted --reset-seed-base 1901000000 \
  --actor-steps 10000 --learner-iterations 1000 --min-wall-seconds 300 \
  --run-dir runs/p5/new-smoke
python scripts/audit_sim_online.py --run-dir runs/p5/new-smoke
```

当前入口仅实现 P5 的显式 oracle 奖励；`--intervention scripted` 使用自动专家，每三个 episode 纠正一个整回合，`none` 禁用纠正。SAC 随机初始化，示范只读取核验过的 train 导出。代码记录每次参数广播/接收及实际应用版本，按服务器已确认 transition 数释放更新额度；不会一次做完所有更新再空等满足时长。`--min-wall-seconds` 同时检查两进程工作时长和首次到末次更新的覆盖时段。

恢复必须使用新 run 目录和累计目标预算：

```bash
python scripts/reproduce_sim.py --demo-path runs/p3/data-001/bc_train.pkl \
  --resume-from runs/p5/old-run --run-dir runs/p5/resumed-new \
  --reset-seed-base 1901000000 --intervention scripted \
  --actor-steps 11000 --learner-iterations 1100 --min-wall-seconds 0
```

父运行的 `commit.json` 是持久化边界，必须保留其引用的 checkpoint 与 replay chunk。每个 commit 都在 actor 暂停、两路上传确认后保存；正常预算退出会保存不足一整块的尾部。恢复核对配置/数据哈希，恢复参数、优化器、模型 RNG、采样 RNG，重建已提交 replay，然后从新的 reset 开始。网络确认过但尚未写入 commit 的数据不保证恢复；进程中断后的这部分数据量应单独报告。

`--interrupt-after N` 专用于本地故障注入：在新采集至少 N 条后 SIGKILL actor 并清理 learner，以 `status=interrupted`、退出码 2 记录。它不表示验收通过。`audit_sim_online.py` 检查完整 transition 序号、纠正分流、实际策略版本、bootstrap 掩码、跨步帧连续性和实际 learner buffer 抽样与原始记录的一致性。

## P6：键盘接管与 USB 演示

2026-09-27：USB A/B 已另行完成 P5 在线工程验收和 P6 键盘工程测试；
共享 SAC 尚无自主插入成功；真人键盘输入/训练链路已核验，因操作困难新增默认鼠标目标模式。
见 [USB 在线报告](reports/sim/usb-online-20260927/README.md)及
[真人接管操作说明](usb-simulation.md#打开真实接管窗口)。

2026-09-24：P6 工程实现及自动验收通过；**20 段真人接管仍待实际操作**，不能用 `--keyboard-test` 代替。证据见 [P6 报告](reports/sim/p6-20260924/README.md)。需要已登录桌面的 `DISPLAY`，不连接机器人。learner 使用 spec-only，actor 使用 GLFW。原 P5 脚本模式继续可用。

```bash
HILSERL_PYTHON="$HOME/miniforge3/envs/hilserl/bin/python" \
  bash scripts/reproduce_sim.sh --intervention keyboard \
  --demo-path runs/p3/data-001/bc_train.pkl --reward-mode oracle \
  --actor-steps 2000 --learner-iterations 200 --training-starts 40 \
  --buffer-period 100 --min-wall-seconds 0 --reset-seed-base 1911000000 \
  --run-dir runs/p6/human-new
```

窗口初始暂停，每次新 episode 也暂停。显示全景、插口近景、模式、接管段数、接触力、transition 和终止原因。Space 继续/暂停；**按住 Shift 加方向键字母**才接管，松开 Shift 或运动键恢复当前 SAC 策略。W/S 为基坐标 X，A/D 为 Y，R/F 为 Z，I/K、J/L、U/O 为三轴旋转。每次接管使用 0.2 的归一化动作，与策略走相同限幅。Shift 单独按住、无输入、相反方向键抵消均不计接管。当前 SAC 是示范辅助的新初始化在线策略，P5 尚未证明自主插入能力。

窗口失焦会清空按键并暂停，重新聚焦后需按 Space；**暂停时按 Backspace** 保存当前尾部并 reset；Esc 或关闭窗口会先停止物理步进，再确认上传、保存 checkpoint、退出两个进程。一次按住/松开运动键构成一段，可跨 episode 累积 20 段。需要在恢复策略、暂停与失焦之间实际操作，不能以程序自动按键冒充真人。后台 learner 在暂停期间仍接收心跳、完成已确认数据对应的更新；进程预算默认最多两小时。

键盘日志记录 press/release/focus/pause/segment 事件；每条 transition 记录输入事件号、接管段、来源、视频帧。只有实际接管动作进入 demo，所有动作进入 online。为使任意时刻暂停复位或退出不会串接相机帧，键盘模式的每条 replay 记录设 `dones=True` 隔离帧堆栈；`masks` 仍只由真实物理终止决定，SAC 的 bootstrap 不变。每条记录约占两个 image slot，P6 建议使用上面的 2,000 transition 小预算。

运行结束后：

```bash
python scripts/audit_sim_online.py --run-dir runs/p6/human-new
python scripts/audit_sim_keyboard.py --run-dir runs/p6/human-new --require-human
```

通用审计核对实际 buffer 抽样；`keyboard_buffer_audit.json` 另在 learner 内逐条核对本轮所有纠正的动作、状态及双路前后图像在两个真实 buffer 中一致。键盘审计解码视频并核对全部事件/动作/帧，至少 20 个非 synthetic 段才允许 `human_acceptance=passed`。少于 20 段或零数据退出不构成 P6 验收。

自动工程复现可在上述命令中使用 `--keyboard-test --actor-steps 240 --learner-iterations 20 --buffer-period 120`；加 `--keyboard-test-lifecycle` 会在 50 条时检查失焦暂停、80 条时暂停复位、150 条时 Esc 提前保存。所有这类证据明确标为 synthetic，恢复不允许混淆 synthetic 和真人会话。

USB 插拔是单独配置的**简化 USB-A 机械外形 + 几何脚本控制**，不是原圆柱任务的学习策略泛化结果。四块实体孔壁留下真实矩形孔腔，插头采用实体碰撞包络，未模拟电气连通、内部弹片、锁止或柔性线缆。原圆柱任务的配置、成功定义和 checkpoint 保留。

```bash
python scripts/demo_usb_sim.py --cycles 3 --run-dir runs/p6/usb-new
# 持续窗口演示（前三轮录制，Esc 结束）：
python scripts/demo_usb_sim.py --cycles 0 --run-dir runs/p6/usb-live-new
# 无头物理与视频复现：
python scripts/demo_usb_sim.py --headless --cycles 1 --run-dir runs/p6/usb-headless-new
```

USB 窗口为原生 GLFW/MuJoCo 双视角，Space 暂停/继续、Esc 结束，失焦暂停。依次执行对准、接近、插入约 9 mm、保持、拔出至约 35 mm 净空、移开；只在首次 reset 做 IK 初始化，循环之间不重置关节或传送物体。`usb-demo.mp4`、逐步轨迹、配置副本和 `report.json` 保存在指定目录。

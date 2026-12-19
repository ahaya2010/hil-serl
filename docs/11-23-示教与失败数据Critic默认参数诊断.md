# 示教与失败数据Critic默认参数诊断

2026-11-23。目标：从BC5500固定策略出发，以成功示教和失败回合训练新critic，检查终局校准与大动作评分。用户已确认项目默认参数、20,000步critic-only、失败以f为准；**训练及检查已完成**。并行完成现有视觉分类器的失败数据测试。原有后台SAC任务、原始回合和replay均未修改。

## 默认参数的含义

按当前项目 `scripts/luoshi_train_sac.py` 和 `luoshi_env/sac_agent.py` 默认配置，而不是把此前实验的覆盖参数当默认值：

| 参数 | 本轮值及说明 |
|---|---|
| actor初始化 | BC5500，D405当前帧，沿用BC的状态归一化 |
| critic初始化 | 新Q头，视觉编码器从BC迁移，ResNet骨干保持原有冻结方式 |
| actor学习率 | 1e-5，配置恢复默认但本轮不更新actor |
| critic学习率 | 3e-4 |
| 温度初值α | 0.01，本轮只训练critic，因此温度参数和优化器固定 |
| 温度学习率/目标熵 | 1e-5 / -3，配置恢复默认但本轮不更新温度 |
| 初始标准差/上限 | 0.05 / 5.0；actor固定，均值和标准差头不训练 |
| 折扣/目标更新τ | 0.995 / 0.005 |
| backup_entropy | False，沿用当前代码默认，critic目标不包含熵项 |
| batch size | 16，每批8条示教、8条失败数据 |
| terminal_fraction | 0，两池内分别均匀有放回抽样，不额外保证终局数量 |
| BC正则/零噪声诊断 | 不启用 |
| 随机种子 | 43 |
| 预算 | 20,000次critic更新，检查0/500/2000/5000/10000/20000 |

20,000次是本次诊断预算，不是收敛保证或训练脚本默认预算。只训练critic，不执行短程actor解冻，不发布到机器人。温度恢复0.01并不意味着critic目标使用熵；两者需区分。动作尺度、控制限速、数据采集配置没有改变。

## 已核验数据

冻结清单：[split.json](../runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123-preparation/split.json)。

| 分组 | 回合数 | 原始动作步（尚未应用插入前缀/等待裁剪） |
|---|---:|---:|
| 示教训练 | 67 | 24815 |
| 示教验证 | 10 | 4622 |
| 失败训练 | 100 | 25763 |
| 失败验证 | 13 | 4254 |
| 原BC测试 | 10 | 不加载、不用于选模型 |

113条失败均为采集程序passed、任务outcome=failure；包括112条online和1条失败demo。失败demo只进入失败池，不进入专家池。今天新增失败56条。旧验证身份保留，新回合按固定随机种子留出约20%；因此整体失败验证比例不必恰为20%。

已核验190条实际加载候选回合的commit、buffer文件SHA256、条数、步序、动作有限值/范围及图像/状态形状。它们共59454个原始动作步；所有失败原始奖励均为0。人工标签代表现场判定，完整性检查不替代逐条实机任务成功判定。

已确认奖励方案：失败以人工f为准，完整回合reward=0、最后一步done=True/mask=0；成功示教沿用之前已冻结的首次视觉插入前缀，只有终局奖励1。此方案是明确的混合奖励来源诊断，不冒称全部由分类器重标。并行分类器测试不更改本轮奖励。

两条示教原始数据包含输入恢复等待，按原训练视图排除非人工等待。一个失败回合在恢复等待时终止：critic诊断保留这个真实零动作终局监督，不将done移到更早的运动动作。其他恢复等待过程步不参与采样。原文件不改。

## 实现和检查

- 数据模块：`serl_robot_infra/luoshi_env/critic_failure_data.py`。
- 训练入口：`scripts/diagnose_luoshi_critic_failures.py`。
- 汇总入口：`scripts/summarize_luoshi_critic_failures.py`。
- 回归检查：`tests/test_luoshi_critic_failure_data.py`，4项通过；训练及汇总代码语法检查通过。

复用既有 `FrozenActorSAC`，固定actor和temperature的完整参数及优化器状态，避免仅清零梯度却推进Adam计数。每个检查点验证冻结条件，保存数据划分、随机状态及模型参数。

评估包含训练/验证成功和失败终局Q及MSE、同一观测下记录动作/BC动作/零动作/BC乘2及乘4/反向动作/逐轴±0.5和±1的评分、平均双Q与min双Q排序、动作梯度方向。另保存训练动作分位数和候选超出全局范围比例。全局范围不能证明状态条件下是否分布外；候选动作没有真实执行结果，评分偏高也不能单凭网络证明反事实回报。

Actor保持固定时，其验证动作MSE应保持不变，不能用它来评价critic改善。终局Q变准也不能代替动作排序检查。

## 复现命令

以下流程已执行。复现时更换输出目录名，输出目录必须不存在；不要覆盖当前结果。

```bash
cd /home/operator/Workspace/vla/hil-serl
luoshi_root="$PWD/runs/luoshi_hil/insertion-v5"
luoshi_critic_run="$luoshi_root/experiments/critic-demo-fail-default-20261123"
bash scripts/luoshi_python.sh -B scripts/diagnose_luoshi_critic_failures.py \
  --source "$luoshi_root/experiments/sac-terminal25-bc5500-20261120-172223" \
  --bc-checkpoint "$luoshi_root/experiments/bc-history1-20261117-095908/training/checkpoints/step_00005500" \
  --buffers "$luoshi_root/replay" \
  --split-snapshot "$luoshi_root/experiments/critic-demo-fail-default-20261123-preparation/split.json" \
  --output "$luoshi_critic_run" --steps 20000 --use-operator-failures
bash scripts/luoshi_python.sh -B scripts/summarize_luoshi_critic_failures.py \
  --run "$luoshi_critic_run"
```

结果存入独立目录，检查点标记仅供诊断、不可直接部署。原训练继续运行。

## 20,000步结果

后续针对“失败数据已有大动作，为什么不把这些Q压到0”的完整逐步核验见：[失败大动作与Critic训练目标核验](11-23-失败大动作与Critic训练目标核验.md)。

[结果网页及四幅曲线](../runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123/index.html)、[完整报告](../runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123/report.json)、[校验结果](../runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123/verification.json)。

应用原来的成功前缀、训练起点和等待过滤后，实际训练池为19856条示教transition＋25604条失败transition；验证池3365＋4110条transition。训练仅从两训练池各抽8条，不将失败接管片段重复加到专家池。7项针对数据划分、奖励、采样和分类器指标的单元检查通过。

| 记录动作所在位置 | 20k平均Q | 明确的目标 | Q MSE |
|---|---:|---:|---:|
| 示教训练成功终局（67条） | 0.87035 | 1 | 0.02475 |
| 示教验证成功终局（10条） | 0.85889 | 1 | 0.02524 |
| 失败训练终局（100条） | -0.24596 | 0 | 0.11711 |
| 失败验证终局（13条） | -0.14668 | 0 | 0.06214 |

失败验证终局MSE从初始化1.18376降至0.06214，成功验证终局MSE从3.26487降至0.02524。终局拟合改善，但失败Q仍偏负，未完全校准。

固定抽取13条失败验证回合的91个非终局观测，30种候选动作逐一评分：

| 候选（其他分量保持BC值） | 相对BC平均Q差 | Q均值高于BC的观测比例 | min双Q高于BC比例 |
|---|---:|---:|---:|
| BC整体乘4（裁到[-1,1]） | +0.01566 | 83.52% | 83.52% |
| 第1分量设为+0.5 | +0.02560 | 100% | 100% |
| 第3分量设为-1，超出训练全局分量范围 | +0.01343 | 100% | 100% |
| 第6分量设为+0.5，超出训练全局分量范围 | +0.00315 | 100% | 100% |

结论：加入失败数据并训练20k后，**对已记录终局的拟合改善，但未消除未见动作的相对高评分**。这轮列出的候选没有Q>1，过程BC动作平均Q反而为负（失败验证-0.41886、示教验证-0.83711）。不能再把本轮现象描述成“绝对Q超过回报上界”；应区分整体偏低与候选动作相对排序。无负奖励、无熵备份时真实回报非负，负估值也说明价值尚未校准。未实际执行候选，所以其真实反事实Q未知，不能凭网络评分独立证明物理动作优劣。

动作全局统计显示训练中已存在部分较大分量，不能笼统说“数据完全没有大动作”。本轮只把确实超出训练各分量最小/最大值的候选明确标作全局范围外；全局范围内也不代表在给定状态下有足够数据。[动作分布证据](../runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123/action-support.json)。

均匀采样的320000个transition中抽到534个成功终局、614个失败终局（终局占0.35875%）；20,000批里18,881批没有终局（94.405%）。这是本次按要求恢复均匀采样的实际统计，没有偷偷增加终局配额。

Actor、温度参数及两者优化器全程固定；alpha=0.01000001（浮点近似0.01），验证动作MSE始终为0.00218426。固定actor下该指标不变化是预期，不说明critic已好或坏。六个检查点0/500/2000/5000/10000/20000的文件哈希通过验证，源commit未变。

与11-21纯成功专家实验相比，本轮同时改变了数据组成及终局采样方式，不能将全部差异单独归因于“补充了失败”。本次是单随机种子离线诊断，未解冻actor、未验证新的实机成功率。

## 同步视觉分类器测试

当前在线奖励模型为单D405 128×128、`visual-classifier-demo-online-20261117-180418/training/checkpoints/step_00005000`，判定规则仍是p>0.85。已对同一113条失败完整回合评估，不裁掉误报后缀，按用户f协议把全部观测作为负类。

[逐回合图片页面](../runs/luoshi_hil/insertion-v5/experiments/classifier-failures-20261123/index.html)、[全部指标](../runs/luoshi_hil/insertion-v5/experiments/classifier-failures-20261123/report.json)、[误报步号及实测相对时间CSV](../runs/luoshi_hil/insertion-v5/experiments/classifier-failures-20261123/false-positive-timing.csv)、[典型误报图](../runs/luoshi_hil/insertion-v5/experiments/classifier-failures-20261123/false-positive-examples.png)。实现为 `scripts/evaluate_luoshi_failure_classifier.py`。

| 评估组 | 回合数 | 观测数 | 误报观测 | 负类准确率/特异度 | 至少一次误触发的回合 |
|---|---:|---:|---:|---:|---:|
| 今天新增失败 | 56 | 5495 | 237 | 95.687% | 23/56＝41.071% |
| 分类器训练/历史测试均未见过 | 110 | 28764 | 281 | 99.023% | 25/110＝22.727% |
| 全部失败（含旧数据，仅汇总） | 113 | 30130 | 281 | 99.067% | 25/113＝22.124% |

另2条是分类器训练集旧回合、1条是其旧测试回合，分别报告，不冒称113条全部独立测试。56条今天新增均不在分类器原训练/测试名单。

今天新增失败的逐观测误报率4.313%，负类BCE=0.22974、Brier=0.04795、最高插入概率0.99804。没有初始观测误触发，所有25条误触发都出现在后续观测。页面保存每个误报回合的首次和最高概率图片；CSV列出全部281个误报观测，概率NPZ保留完整序列。

此处观测数按“初始观测＋每个动作步的next_observation”计算，即N+1，不是相机原生帧数；图片可能在临近动作步复用。观测j对应动作步j-1之后的图，CSV时间来自记录的单调时钟。

只有负类，因此准确率等于特异度；成功召回率、ROC-AUC和完整分类表现无法由本次负类测试估计，报告保持null，未伪造为0或100%。新失败准确率看似较高，但41.07%的回合会被单次阈值误报终止，不能仅凭逐观测准确率认为视觉奖励已可靠。

本轮critic人工失败奖励不受误报影响。后续若改进分类器，应另外保留独立验证/测试组，加入这些贴近接口但未插入的负样本；不要全部训练进去后再用同一批报告泛化。现有成功示教的奖励前缀仍继承此前分类器，未在本次重新做人类插入时刻校准。

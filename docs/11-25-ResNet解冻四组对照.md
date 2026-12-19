# ResNet解冻四组对照

## 用户要求与实验设计

在此前标准差×BC四组实验基础上，只新增ResNet主干解冻，重新运行A/B/C/D，各1000 learner steps；保留原四组作为冻结基线。

| 组 | 标准差 | BC-MSE权重 |
|---|---|---:|
| A | 从BC原有分布继承，继续学习 | 0 |
| B | 从BC原有分布继承，继续学习 | 10 |
| C | 从初始化起恒为0.0001 | 0 |
| D | 从初始化起恒为0.0001 | 10 |

α恒为0.01、关闭温度更新；Actor/Critic学习率1e-6，batch256、CTA2、gamma0.98、终局均匀采样、RL池50:50、种子43。保持BC1000动作头与Critic20k共享编码器/Q/target初始化，优化器重新初始化。当前帧、单D405、128×128输入均不变；不重训初始BC或Critic20k。

冻结数据、训练/验证划分、视觉奖励前缀从上一轮inputs复制，校验哈希不变，不混入后续新采回合。BC监督仍仅取训练demo人工动作；视觉奖励沿用既有口径。原数据、线上Learner和采集配置不改，本轮不发布参数到真机。

目录：`runs/luoshi_hil/insertion-v5/experiments/sac-resnet-unfrozen-sigma-bc-factorial-20261125`。`commands.json`保存四组完整命令，`run_four.py`按顺序训练及评估。

## 解冻范围及代码

此前不是整个共享编码器冻结：空间池化、投影等层已可更新，但 `ResNetEncoder` 的 `pre_pooling` 分支直接对主干特征执行 `jax.lax.stop_gradient`。

- `serl_launcher/serl_launcher/vision/resnet_v1.py` 增加默认True的 `freeze_backbone` 字段。保持原输出和参数结构；只有显式关闭时，pre-pooling特征允许梯度通过。
- `serl_robot_infra/luoshi_env/sac_agent.py` 读取checkpoint模型设置 `sac.train_resnet`，默认False。解冻覆盖 `conv_init`、`norm_init`、全部ResNetBlock及其可学习参数，共4,905,792个主干参数。预训练日志5.418792M含源模型中未全部用于本任务的参数，不等于实际解冻量。
- `scripts/luoshi_train_sac.py` 增加 `--train-resnet` / `--no-train-resnet`；默认不解冻，resume未指定则继承，指定冲突则拒绝改变续训语义。设置进入训练配置及每个checkpoint metadata，重新加载仍保留。
- Actor的 `Policy` 原本在共享编码器输出处使用stop_gradient，本次不改变。主干由Critic损失更新；Actor头利用更新后的共享特征，BC-MSE不直接更新主干。Target网络继续按原tau=0.005做Polyak更新，不经梯度优化。

因此“解冻”指允许Critic训练主干，而不是另加一份Actor独立视觉网络，也不是让Actor/BC损失同时训练视觉主干。

## 验证和评估口径

`tests/test_luoshi_train_resnet.py` 使用真实共享ResNet SAC：同一个序列化初始state在冻结与解冻实例均可加载，初始确定性动作一致；Critic-only更新时冻结主干完全不变、解冻主干发生变化，Actor头、Actor和温度优化器保持不变。该测试通过。原训练默认架构、BC迁移/保存加载、CTA更新调度、优化器隔离4项测试通过。

每组训练1000 learner steps（2000 Critic更新、1000 Actor更新），重新加载初始/最终checkpoint评估同一10条demo验证回合、3365帧。

- 用户三图：逐帧Online `Q(s,a_demo)-Q(s,[0,0,-1,0,0,0])`；Target网络同一帧对应评分差；Actor确定性动作与demo的MSE。
- 附加指标：平均动作幅度、标准差、NLL、视觉零奖励验证终局Q与MSE。零奖励终局只有7个，不能视为全部人工failure统计。
- `scripts/summarize_luoshi_sigma_bc_factorial.py` 汇总当前四组。
- `scripts/compare_luoshi_resnet_factorial.py` 按A/B/C/D分别对比冻结基线，核验初始化state、数据/划分/采样/RNG一致，并直接读取真实checkpoint，统计在线及target主干参数变化，确认确实解冻。

标准差方案仍同时改变有效初值与可学习性；A/B初始均值约0.019，C/D从开始固定0.0001。动作MSE衡量接近示教，并非真机成功率；单个候选的Q排序不能证明全动作空间评分正确。所有指标均是执行倍率缩放前的模型输出。

## 完成结果：冻结 → 解冻

四组全部完成1000 learner steps，均保存 `training/checkpoints/step_00002000` 并成功重载。以下采用独立重载后的3365帧评估结果；训练过程评估与重载可能有float32量级差异。

| 组 | 动作MSE ↓ | MSE相对变化 | Online正Q差比例 ↑ | Target正Q差比例 ↑ | 视觉零奖励终局Q（目标0） |
|---|---|---:|---|---|---|
| A 可学习σ、无BC | 0.056388 → 0.066609 | +18.13% | 46.86% → 36.79% | 52.66% → 42.85% | 0.302324 → 0.314594 |
| B 可学习σ、BC10 | 0.002335 → 0.002314 | -0.89% | 90.97% → 92.45% | 91.89% → 93.88% | 0.088627 → 0.093580 |
| C 固定σ、无BC | 0.077393 → 0.141283 | +82.55% | 47.79% → 35.42% | 53.82% → 41.19% | 0.354977 → 0.395207 |
| D 固定σ、BC10 | 0.002226 → 0.002199 | -1.24% | 89.90% → 88.62% | 91.08% → 90.31% | 0.094328 → 0.098221 |

共同初始化动作MSE约0.002644，Online正Q差96.82%，Target正Q差96.91%，视觉零奖励验证终局平均Q约-0.000820。

解冻组补充数值：

| 组 | 平均绝对动作 | σ均值 | Online Q差均值 | 零奖励验证终局Q的MSE |
|---|---:|---:|---:|---:|
| A | 0.163119 | 0.141146 | 0.000486 | 0.182537 |
| B | 0.019688 | 0.108776 | 0.044145 | 0.023446 |
| C | 0.268277 | 0.0001 | -0.003243 | 0.300461 |
| D | 0.018577 | 0.0001 | 0.043808 | 0.024840 |

### 分析

本轮不支持“冻结ResNet就是主要瓶颈，解冻就会整体变好”。A/C没有BC约束时，解冻后动作误差和候选排序都进一步退化，C组平均Q差甚至小于0。固定小随机标准差仍不能限制策略均值漂移。

B的动作MSE略降、Online/Target排序略升，但零奖励终局Q及其MSE变差；D的动作MSE略降，Q排序和终局校准却变差。不能只挑MSE下降或B的排序上升宣布整体改善。3365帧来自10条回合，帧之间相关；本轮单种子、小幅差异未做显著性检验。

共享特征会随Critic训练变化，Actor头同时需要适应这些变化。解冻扩大了可调整范围，既可能改进表征，也可能让视觉表征与策略进一步偏移。实验直接证实的是上述结果和真实参数变化；未进一步把“视觉特征漂移”“Q动作梯度失真”“Actor适应速度”各自的贡献分离，不能仅凭这组结果指定某一个为唯一原因。

对当前任务，仍应保留BC均值约束；这轮证据不足以支持把线上配置默认改为解冻。D的确定性动作MSE最低，但Critic未优于初始化，也未实测真机成功率。A/B可学习σ仍增长，不应把均值动作稳定等同于随机动作始终很小。

### 确认确实解冻与公平比较

四组冻结基线的ResNet在线主干参数变化均为0。四组解冻版的主干参数变化如下（共4,905,792个参数）：

| 组 | 发生变化的参数比例 | 参数变化RMS | 最大绝对变化 |
|---|---:|---:|---:|
| A | 98.133% | 0.00020733 | 0.00179511 |
| B | 98.152% | 0.00009037 | 0.00084227 |
| C | 98.197% | 0.00023404 | 0.00206084 |
| D | 98.151% | 0.00010049 | 0.00097733 |

解冻版Target主干也均发生非零Polyak更新。全部八组初始化state的SHA256一致：`b58b26db429c9055d829567ac75b07603978773e6457dba7ebb5222319bc0181`。每组与冻结基线的训练数据、划分、奖励manifest、采样规则、最终数据RNG状态一致。日志核验α始终0.01、温度更新数0，C/D真实初末状态σ为0.0001。代码版本摘要另存 `implementation-sha256.json`。

5项相关测试、4组完整训练/真实权重重载、八组参数/采样一致性核验均通过。对照图已查看，页面本地链接已检查。原在线Learner与采集模型未切换。

- [冻结与解冻统一对比页面](../runs/luoshi_hil/insertion-v5/experiments/sac-resnet-unfrozen-sigma-bc-factorial-20261125/index.html)
- [解冻版四组训练曲线及用户逐帧三图](../runs/luoshi_hil/insertion-v5/experiments/sac-resnet-unfrozen-sigma-bc-factorial-20261125/four-way.html)
- [参数变化与一致性证据](../runs/luoshi_hil/insertion-v5/experiments/sac-resnet-unfrozen-sigma-bc-factorial-20261125/backbone-update-evidence.json)

复现汇总命令：

```bash
bash scripts/luoshi_python.sh -B scripts/summarize_luoshi_sigma_bc_factorial.py \
  --root runs/luoshi_hil/insertion-v5/experiments/sac-resnet-unfrozen-sigma-bc-factorial-20261125
bash scripts/luoshi_python.sh -B scripts/compare_luoshi_resnet_factorial.py \
  --frozen runs/luoshi_hil/insertion-v5/experiments/sac-fixedstd0001-alpha001-paired-20261125 \
  --unfrozen runs/luoshi_hil/insertion-v5/experiments/sac-resnet-unfrozen-sigma-bc-factorial-20261125
```

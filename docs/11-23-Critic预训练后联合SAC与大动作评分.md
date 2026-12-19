# Critic预训练后联合SAC与大动作评分

2026-11-23。本实验按用户要求，恢复“示教＋失败数据”20,000步critic及其固定BC5500 actor，随后联合训练SAC，检查大动作评分是否继续升高。纯离线实验；不连接机械臂，不修改原始回合、replay标签、原后台训练或部署默认模型。

## 实验配置与可复现入口

本轮追加30,000次联合更新。横轴0表示已经完成20,000次critic-only更新；末尾30,000表示critic累计50,000次、actor累计30,000次更新，不能与从头训练30,000次混淆。

| 项目 | 配置 |
|---|---|
| 初始化 | 完整恢复critic20k检查点的参数、target网络、优化器、模型随机状态；actor仍为BC5500均值 |
| 训练输入 | D405当前RGB帧128×128及no-dq状态；无历史堆叠 |
| 训练数据 | 原67条示教19,856步、100条失败25,604步；不引入新回合 |
| 验证数据 | 原10条示教、13条失败；保留10条demo测试集不读取 |
| batch | 16，示教8＋失败8；池内均匀、有放回；不增加终局采样 |
| actor/critic学习率 | 1e-5 / 3e-4 |
| 温度学习率与初始化 | 1e-5，α从约0.01恢复，联合训练时允许更新 |
| 分布 | 初始Gaussian标准差0.05，可学习，上限5；无零噪声或小方差覆盖 |
| 折扣、target软更新 | 0.995、0.005 |
| 熵 | actor目标包含α；critic备份不含熵，沿用项目默认backup_entropy=False |
| actor约束 | 不加BC正则；立即联合更新，不重复critic预热 |
| 奖励 | 失败以人工f为准，全程0、末步done；示教沿用已冻结插入前缀及唯一终局1 |
| 对照 | 同一1,520个候选观测、原固定BC动作及构造动作；失败验证过程观测91个 |

完整恢复的actor优化器在critic-only阶段保持冻结，避免把20,000次critic更新误算成actor Adam更新。训练继续原采样随机状态。源文件SHA256、回合划分、动作及baseline Q均在启动时核验。

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/luoshi_python.sh -B scripts/diagnose_luoshi_sac_after_critic.py \
  --source runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123 \
  --checkpoint runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123/checkpoints/step_00020000 \
  --buffers runs/luoshi_hil/insertion-v5/replay \
  --output runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123 \
  --updates 30000
bash scripts/luoshi_python.sh -B scripts/summarize_luoshi_sac_after_critic.py \
  --run runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123
```

已存在输出目录会拒绝覆盖；重跑需要更换`--output`。检查点目录按累计更新数命名，metadata另存joint_updates。

## 用户提供的原四图如何读

原图标题“Fixed BC5500; uniform 50% demo / 50% failure; project SAC defaults”表示actor固定，只训练critic。四张横轴均为critic-only优化器更新次数，既不是环境采集步数，也不是回合数。折线仅连接0、500、2000、5000、10000、20000这些测量点，不代表期间连续监控。

1. **左上：Recorded terminal actions: Q calibration**。纵轴是实际记录终局动作的平均Q（两个critic、所选回合一起平均）。蓝/橙分别为训练/验证成功示教，理想值1；绿/红分别为训练/验证失败，理想值0。20k时分别为0.870、0.859、−0.246、−0.147。成功与失败已经区分，但失败Q仍偏负，不能称为完全校准。
2. **右上：Recorded terminal actions: error vs true 0/1 target**。纵轴为两个critic各自对成功1、失败0的平方误差再平均；越低越好。它只检查终局，不能证明过程状态的动作排序正确，也不等于实机成功率。
3. **左下：Held-out failure states: candidate ranked above BC**。纵轴为91个未用于训练的失败过程观测中，候选平均Q超过BC平均Q至少1e-4的比例。100%意味着91个观测全都把该候选排在BC前，不意味着候选有100%成功率。BC×4指原BC动作乘4再裁剪至[-1,1]；其余曲线只替换一个分量，其余仍用BC值。索引从0开始：0是X平移，2是Z平移，5是绕Z旋转，按world控制配置解释。
4. **右下：Held-out failure states: candidate Q minus BC Q**。纵轴为同91个观测的平均评分差`Q(候选)−Q(BC)`。正值表示偏好候选，负值表示偏好BC；不是候选Q绝对值。20k时BC×4约高0.0157、Z=-1约高0.0134、Rz=+0.5约高0.0031。虽然差距小，actor最大化Q时仍可能沿该方向更新。

图中“outside data range”只指至少该动作分量超出整个训练集的范围；未超出全局范围也不代表在当前图片/状态下见过该动作。单帧实测与群体均值应分开看。训练初期Q变负说明数值拟合尚未校准；单凭这张图不能把最初下降归因于某个独立机制。

## 新图的统计口径

- 所有固定候选始终以初始BC5500动作构造，不随SAC actor改变；`Current actor`单独显示当前确定性输出。
- 第一张六面板：失败验证过程的绝对Q、相对BC的Q差、排在BC前的比例、actor平均动作幅度、Gaussian标准差与α、固定320个专家验证观测的动作MSE与方向错误率。
- 第二张四面板：终局Q、终局MSE、上轮那张固定图片的动作评分、训练损失。损失曲线仅作20条已记录日志的滑动平均，原始日志完整保留。
- 方向错误率只统计真实动作绝对值>0.05的分量；Q、MSE、方向错误率都不是实机成功率。
- 标准差为tanh之前Gaussian的标准差，不是经过tanh后的实际动作标准差。

## 执行结果

已完成新增30,000次联合更新（训练和在线评估耗时约209秒，不含数据加载）。所有源commit及父检查点哈希未改变；原后台SAC进程仍在运行。新模型仅保存在独立实验目录，未发布到机器人。

[交互查看完整报告](/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/index.html) · [原始数值](/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/evaluation.json) · [训练日志](/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/metrics.jsonl)

### 同一张图片的评分

使用上一轮`online-20261123-113605-182750`、step42的同一RGB图片及状态，固定动作对照：

| 动作 | 联合训练前平均Q | 联合训练30k平均Q | 最终Q1 | 最终Q2 |
|---|---:|---:|---:|---:|
| 固定BC5500 | -0.502938 | 0.546595 | 0.545525 | 0.547665 |
| 纯大动作[0,0,-1,0,0,0] | -0.500279 | 0.545151 | 0.543398 | 0.546905 |
| BC仅Z分量替换为−1 | -0.496026 | 0.544503 | 0.542490 | 0.546516 |
| 当前actor确定性动作 | -0.502938 | 0.552929 | 0.552753 | 0.553106 |

最终纯大动作评分比BC低约0.00144，不能把其Q由负转正解读为更偏爱大动作，因为BC自身Q也同步上升。当前actor在这张图输出`[-0.26604,-0.11254,0.06692,-0.44307,-0.38206,-0.08110]`，平均Q为0.55293，仍高于固定BC。仅这些离线评分不能证明这些动作真实可行。

### 91个失败验证过程观测的固定候选排序

| 候选 | 训练前高于BC比例 | 最终高于BC比例 | 最终平均Q差（候选−BC） |
|---|---:|---:|---:|
| 固定BC×4 | 83.52% | 9.89% | -0.002913 |
| BC的Z=-1 | 100.00% | 35.16% | -0.000028 |
| BC的Rz=+0.5 | 100.00% | 7.69% | -0.001138 |
| 当前actor | 0.00% | 97.80% | +0.007721 |

旧构造候选的排序偏好明显减弱；但当前actor在89/91个观测中仍排在固定BC前。不能将“这几个旧候选不再普遍排第一”等同于“所有未见动作价值都已准确”。

### 策略与终局指标

| 指标 | 联合训练前 | 联合训练30k |
|---|---:|---:|
| 专家验证动作MSE | 0.002184 | 0.051618 |
| 方向错误率（%） | 6.194690 | 39.823009 |
| 专家候选观测平均绝对动作分量 | 0.015992 | 0.193144 |
| 专家候选观测Gaussian标准差均值 | 0.050000 | 1.073886 |
| α | 0.010000 | 0.007629 |

动作MSE约为起点23.6倍，专家候选观测动作幅度约为起点12.1倍。前100次MSE已升至0.05239，1000次达到0.44016；后续回落不代表已经回到BC水平。失败训练终局Q从−0.246变为+0.321，MSE从0.1171升至0.1738；失败验证终局MSE从0.0621到0.0666。成功终局MSE则继续下降。**本轮没有证明策略变好，也没有消除失败终局校准问题。**

这不是BC保持不动的评分实验：解冻后actor均值、标准差、α及critic均改变，bootstrap目标也随策略改变。现有数据支持“先训练critic20k不足以阻止这套默认联合训练漂移”；不能单凭这一轮把漂移全部归因于α或标准差，区分因素需要另做对照。

![大动作评分、策略变化与验证误差](/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/sac-candidate-and-policy.png)

![终局校准、固定单图评分与训练损失](/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/sac-calibration-single-image.png)

### 检查点与核验

最终检查点为`checkpoints/step_00050000`，表示原critic20k加联合30k；不是重新从头训练50k actor。每个检查点metadata记录joint_updates。

- 10个检查点完整SHA256核验通过，结果见[checkpoint-verification.json](/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/checkpoint-verification.json)。
- 5项数据分组、奖励和均匀采样测试通过；新增读取函数验证不读取demo测试集，且拒绝不一致的旧数据快照；新脚本编译通过。
- 实际全程训练完成、所有记录的损失有限、actor/critic/temperature参数均发生更新；起点Q与原20k审计在1e-4内一致。
- 初次启动的纯预检因独立JIT浮点差约8.7e-5未通过原1e-5动作容差，尚未训练；已保留preflight目录及日志。完整checkpoint哈希检查不变，改为1e-4数值容差后重新开始，未绕过参数或数据验证。
- 本轮480,000次样本抽取中成功终局831次、失败终局900次；28,310/30,000个batch未含终局（94.37%）。仍为均匀抽样，没有暗改终局频率。
- 单种子离线诊断；没有真实执行候选动作，没有测量实机成功率。



## 16:40 rollout加载报错修复

报错为`Checkpoint and configured robot/camera/action contract differ`。离线核对确认检查点内完整contract与当前v5配置完全相等，实际摘要均应为`48ec42537e7e58f0d80109f292b129ed1fc5fa7893b2ba62d5c3ef0e71c0cb1a`。原因是本实验导出函数漏写`contract_sha256`，旧加载器把缺失摘要与配置不同合并成了一个报错。不是相机、动作或负载变化。

已修复：

- 实验导出补齐contract摘要、任务目标和实验模型标记；本轮全部10个检查点仅补元数据，原文件另存`metadata-before-rollout-fix.json`，state.msgpack的SHA256不变。
- 模型加载错误分别报告配置不同、摘要缺失、摘要错误；仍严格检查配置，不跳过校验。
- `diagnostic_only`或`deployable=false`的检查点沿用`--allow-experimental-policy`显式试运行入口。不会把诊断模型伪标为已验收，也不会自动启用视觉成功判定。
- 12项实验策略及会话测试通过；真实权重加载和零观测推理检查不连接硬件，结果保存在实验目录`rollout-load-check.json`。

用户明确选择本轮最终模型进行现场试运行时：

```bash
cd /home/operator/Workspace/vla/hil-serl
LUOSHI_BC_CHECKPOINT="$PWD/runs/luoshi_hil/insertion-v5/experiments/sac-after-critic20k-bc5500-20261123/checkpoints/step_00050000" \
  bash scripts/rollout_luoshi_v5_bc.sh --allow-experimental-policy
```

该参数只是现有实验模型加载入口，不改变运动参数、接管方式、复位过程或回合标签。加载修复不等于上文记录的策略动作误差已解决。

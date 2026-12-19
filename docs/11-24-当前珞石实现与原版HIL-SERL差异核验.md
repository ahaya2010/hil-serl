# 当前珞石 v5 与官方 HIL-SERL 实现差异核验

核验日期：2026-11-24（Asia/Singapore）。本次只读核验、补充文档；未改变训练参数、模型、数据或机器人控制。

## 对照基准与范围

官方仓库是 [rail-berkeley/hil-serl](https://github.com/rail-berkeley/hil-serl)，本地 origin 是另一个 fork，不能把本地 HEAD 当成官方原版。本次下载并固定官方提交 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`（官方提交日期 2025-10-27），对照16份核心源文件，另沿调用链检查本地 Luoshi 模块、已落盘配置和运行进程。覆盖 SAC、BC、视觉编码器、奖励、双池、Actor–Learner 和 v5 采集接口；不是对仓库全部硬件/仿真文件逐行审计。

证据保存在 [upstream-audit-20261124](../runs/luoshi_hil/insertion-v5/experiments/upstream-audit-20261124/)：

- `sources.json`：官方提交、文件哈希、是否相同；首次尝试的 `common/train_state.py` 不存在，实际实现是随后下载的 `common/common.py`。
- `upstream/`、`diffs/`：官方源文件快照和逐文件差异。
- `local-config-summary.json`：后台训练、最新 BC 正则实验、BC5500 的配置摘要及源配置哈希。
- `encoder-sharing-check.json`：CPU 上最小 Flax 参数共享验证。

这里要区分三套东西：官方通用连续动作 SAC、官方 USB 抓取插入任务（还包含离散夹爪学习）、本地只有插入动作的 v5。以及本地后台在线 Learner 和后来固定数据的离线诊断实验，也不是同一个训练任务。

## 1. 直接影响学习行为的差异

| 项目 | 官方发布实现 | 本地后台 v5 Learner | 最新 critic20k + 随机 SAC/BC10 对照 |
|---|---|---|---|
| batch size | 256 | 16（8+8） | 16（8+8；另有 Actor BC 监督批） |
| critic:actor 更新安排 | `cta_ratio=2`：一次 critic-only，再一次联合更新，分别重新采样 | 前500次 critic-only，此后每次联合更新；没有 cta 循环，有效1:1 | critic预训练20k后联合30k；联合阶段1:1 |
| Actor/Critic 编码器 | 共享同一个 EncodingWrapper 参数 | 两个独立编码器，初始化时复制BC特征 | 同左 |
| Actor 学习率 | 3e-4 | 1e-6 | 1e-5 |
| Critic 学习率 | 3e-4 | 3e-4 | 3e-4 |
| Temperature 学习率 | 3e-4 | 1e-5 | 1e-5 |
| discount | 通用训练默认0.97；官方USB任务0.98 | 0.995 | 0.995 |
| 初始化 | ImageNet视觉主干；没有要求先用BC5500初始化策略 | BC5500均值和特征；新Q头；初始高斯std显式0.05 | BC5500 + 已训练20k的critic |
| Actor MLP dropout | 通用SAC未配置dropout | 0.1 | 0.1 |
| Actor BC 正则 | 没有 | 没有 | 权重10，仅约束确定性输出；成功demo＋审核成功接管 |
| RL池内容 | 一半demo/干预，一半在线经验（含成功失败） | 一半demo/干预，一半准入online | 一半成功demo，一半失败回合；不是完整online池 |
| 终局采样 | 池内普通均匀采样 | 普通均匀采样 | 普通均匀采样；不是历史terminal25实验 |
| 新数据与训练预算 | Learner达到启动数据量后异步循环；没有当前这种固定新增步预算 | 每新增合格transition追加0.25次更新预算，预算耗尽等待 | 固定数据、固定30k联合更新，不接入新回合 |
| 真机动作采样 | 官方训练Actor使用 `argmax=False` 随机采样 | 本地Actor默认deterministic；可显式选stochastic | 训练内部随机；常用rollout脚本仍deterministic |

来源：[官方训练循环](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/train_rlpd.py)、[官方默认配置](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/examples/experiments/config.py)、[官方工厂](https://github.com/rail-berkeley/hil-serl/blob/c32939bccb65f3b8c43a9f9add3d322d4ab0264a/serl_launcher/serl_launcher/utils/launcher.py)、本地 [luoshi_train_sac.py](../scripts/luoshi_train_sac.py)、[sac_agent.py](../serl_robot_infra/luoshi_env/sac_agent.py)、两个实验的配置摘要。

“项目默认参数”不能等同“官方默认参数”。本地CLI默认 actor_lr=1e-5、batch=16、discount=0.995、temperature_lr=1e-5；后台实际还把actor_lr降到了1e-6。此前实验名称中的 default 指本地入口默认，不能用于声称原样复现论文。

`cta_ratio` 与 `online_utd` 不是同一参数。前者是 critic/actor 的更新频率比；后者在本项目中控制新增数据带来的更新预算。只做一次20k critic预训练也不等于后续一直采用2:1。

### 编码器共享差异尤其需要注意

官方 `SACAgent.create_pixels()` 把同一个 `encoder_def` 同时传给 Actor 和 Critic。Flax `ModuleDict` 保留共享关系：编码器参数只出现一次，critic调用使用的也是这套参数。本地 `create_sac()` 则调用两次 `encoder()`，参数树里 Actor、Critic 各有一份。

双方 `Policy.__call__()` 都使用 `stop_gradient=True` 截断 Actor 对编码器的梯度。因此：

- 官方：critic损失可以更新共享的空间池化、投影和状态编码部分，Actor随后用到这些更新后的特征；冻结的ResNet卷积主干仍不更新。
- 当前珞石：critic更新自己的池化/投影/状态编码，不能同步给Actor；Actor独立编码器也不接收Actor损失梯度。当前BC正则没有改变这一点。
- 本地BC同样经过这个Policy类，不能笼统说“BC/SAC把整套视觉编码器都微调了”。需区分冻结ResNet主干、可训练投影、共享关系及实际损失梯度路径。

最小结构验证结果：官方共享模式仅 `modules_actor/encoder` 一份；本地独立模式另有 `modules_critic/encoder`。本地文件开头“following upstream frozen ResNet convention”只适用于冻结主干，不代表共享结构相同。

这是已确认的架构差异，尚未做共享/独立的同数据同种子对照，不能直接断言它造成了大动作偏好。

## 2. BC训练也不是原版原样使用

| 项目 | 官方BC入口 | 本地BC5500对应实现 |
|---|---|---|
| 损失 | 高斯动作分布负对数似然 NLL | 确定性动作MSE |
| MLP | 512×512×512，dropout0.25 | 256×256，dropout0.1 |
| 动作分布 | 官方BC工厂不做tanh squashing | 使用tanh动作分布，MSE监督mode |
| 学习率 | 3e-4 | BC5500元数据为1e-4 |
| 状态处理 | 任务配置选择proprioception | 去掉dq，训练集拟合均值/尺度再归一化 |
| 历史帧 | 官方USB `obs_horizon=1` | 本次v5也是1；额外支持逐帧共享RGB编码的多帧历史 |
| 模型选择 | 原入口训练/保存流程 | 新增回合级划分、动作MSE/方向错率、测试集和部署契约校验 |

BC的MSE没有训练方差输出头，所以转SAC时显式重置该头到std0.05。这是本地迁移设计，不是官方规定的探索标准差。SAC后续仍学习标准差；初始alpha0.01也不是永远固定0.01。

来源：[policies.py](../serl_robot_infra/luoshi_env/policies.py)、[model_inputs.py](../serl_robot_infra/luoshi_env/model_inputs.py)、官方快照 `utils/launcher.py` 与 `agents/continuous/bc.py`。

## 3. Actor–Learner与数据流的区别

官方保留在线采样、人工干预、双池和网络广播。原Actor逐步把transition加入本地队列，所核验入口在回合结束调用 `client.update()`；不能把它描述成必然每个环境步都立即传输。收到广播后回调更新策略参数。

本地另实现了 [actor_learner.py](../serl_robot_infra/luoshi_env/actor_learner.py)、[live_replay.py](../serl_robot_infra/luoshi_env/live_replay.py)：

1. 完整回合先落盘/提交，再通过共享文件系统的commit描述准入；Learner会校验契约、奖励和已用数据。
2. 普通采集/固定模型rollout也能通过 `--watch-replay` 被Learner发现，并重算视觉奖励前缀。
3. 专用 [luoshi_actor.py](../scripts/luoshi_actor.py) 才会拉取并应用Learner参数，而且在回合边界应用。
4. [rollout_luoshi_v5_bc.sh](../scripts/rollout_luoshi_v5_bc.sh) 是加载指定checkpoint做连续评测，**不会因为后台正在训练就自动换成最新权重**。采集与训练同时运行，不等于行为策略在同步更新。
5. 当前后台PID 3094483 的落盘状态是step12802、`waiting_for_online`，新增准入47211步，预算12802。此状态仅代表本次核验时刻，非永久状态。

还发现文档残留：公共入口旧条目写rollout默认BC5500，但当前shell无环境覆盖时的fallback实际是 `sac-after-critic20k-bc5500-20261123/checkpoints/step_00050000`。本次仅更正文档描述，不擅自切换用户部署模型。运行时应以“本批使用”打印路径为准，文件名中的bc不能证明实际加载BC。

## 4. 任务、输入、动作和奖励适配

| 项目 | 官方USB抓取插入例程 | 当前珞石v5 |
|---|---|---|
| 任务与夹爪 | 抓取并插入，`single-arm-learned-gripper`，含离散grasp critic及夹爪惩罚 | 已夹住USB，只学插入；夹爪回合内固定，无夹爪策略/Q/惩罚分支 |
| 策略视觉 | side_policy、wrist_1、wrist_2 | 单路D405 `wrist_left`，固定ROI→128×128 RGB |
| 当前帧 | obs_horizon=1 | visual_history=1，同样只有当前帧 |
| 状态 | TCP pose/vel/force/torque、gripper pose | 原始23维q/dq/XYZ/旋转表示，no-dq后16维并归一化；附加力矩仅记录，不进模型 |
| 动作/频率 | Franka笛卡尔增量及夹爪，基类默认10Hz | 6维归一化笛卡尔速度，20Hz提交、底层RT执行；动作尺度不能直接互换 |
| 奖励相机与条件 | 独立side_classifier；概率>0.7并有额外state条件；不同任务阈值不同 | 当前分类器D405；插入阈值>0.85，分类器版本和验收状态入档 |
| 成功终止 | wrapper `done = done or reward`，首次成功终止 | 训练视图在首次确认插入处终止，只给一次1；保留原始回合录像 |
| 失败奖励 | 环境reward/终止语义 | 最近失败诊断按人工f整条0、末步terminal；后台视觉准入是另一套流程 |
| 复位 | 环境reset | y后独立退出采集，再后退/回固定姿态；复位不混入插入任务训练 |

官方USB任务还有hybrid gripper分支，不能只拿通用6维连续SAC说是它的全部实现。本地适配并不要求恢复多相机或夹爪学习；这些差异主要由任务定义和硬件决定。

本地额外实现原图/小图异步写盘、无损压缩、延后视频编码、软件时间配对、训练区间视图、标注页、逐帧评测、力矩侧录和部署契约校验。它们不是SAC损失本身，但裁剪、准入和奖励重标会改变实际训练分布，应保留版本。

## 5. 哪些核心机制确实与官方一致

普通随机SAC分支仍使用官方SACAgent损失；对比 `sac.py`，当前差异只是新增可选small-cnn构造分支，现用ResNet路径不走它。

- 双Q ensemble=2；TD目标取target双Q最小值。
- TD损失为预测Q对自举目标的平方误差。
- target软更新tau=0.005。
- tanh Gaussian；learnable std，默认范围1e-5至5。
- Actor目标包含alpha×log_prob；温度自动学习，默认初值0.01。
- target entropy按连续动作维度取 `-dim/2`；当前6维所以-3。官方带夹爪任务不能直接按原始7维动作照搬计算。
- **官方工厂本来就设 `backup_entropy=False`**，因此当前普通分支的TD目标 `r + gamma * mask * min Q_target(s',a')` 没有熵项，不是珞石适配删掉的。Actor保留熵与TD不加熵可以同时成立。
- demo/干预池与online池50:50的基本采样机制保留。50:50不保证两池内容、样本数或终局比例与原例程相同。
- ImageNet ResNet10卷积主干冻结的实现文件与官方一致；这不等同于所有投影层都冻结。

另有继承自上游的细节：`networks_to_update` 用零loss替代未选网络，底层仍调用其optimizer，可能推进Adam计数、衰减已有动量。因此不能把之前预热Adam计数问题全归因于本地新写SAC损失。长500步预热是本地新增使用方式，已做独立诊断；后台原进程未热修。诊断中严格冻结参数/optimizer的实验要单独看其脚本，不能推定所有入口都已修复。

## 6. 如何解释既有实验与后续对照

本地已是“基于HIL-SERL底层实现的珞石插入适配和实验系统”，不能称为只换机械臂、完全保持官方训练算法设置。

特别应区分：历史terminal25提高终局采样；std上限/初值实验改变探索分布；std恒0实验移除了熵/温度更新，不是标准随机SAC；BC10实验新增Actor监督损失；critic20k是离线预训练。它们都有独立目录，没有自动成为后台在线训练配置。

如果要核实偏离原因，建议建立新的固定数据对照，依次核查共享编码器、2:1更新调度、batch256及官方学习率/discount，而不是直接改正在运行的任务或把已有checkpoint续训后称作“原版”。先检查显存和时间预算；旧权重的独立编码器结构也不能无说明地强行装到共享结构。

核验仅确认差异与梯度路径。终局拟合改善但未见动作排序不好，可能受到数据覆盖、奖励误触发、外推误差和这些设置共同影响；不能只凭这份差异表断定某一个参数就是因果来源。以同数据同种子的受控实验及实际成功率验证为准。

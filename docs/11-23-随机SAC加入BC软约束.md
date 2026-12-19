# 随机 SAC 加入 BC 软约束

2026-11-23，用户确认：从 BC5500 + 预训练 critic20k 启动新实验；保持原 RL 数据和五五采样；成功 demo 与已审核成功接管用于 BC 监督；权重 10，新增训练 30,000 次。实验为离线诊断，不替换真机部署模型。

## 设计

Actor 损失为：

\[
L_\pi = \mathbb E_{s,a\sim\pi}[\alpha\log\pi(a|s)-\operatorname{mean}_j Q_j(s,a)]
+\lambda\mathbb E_{(s,a_D)\in D_H}\left[\frac1d\|\tanh\mu_\theta(s)-a_D\|^2\right].
\]

- 第一项完整复用项目 SAC。随机动作仍为 `tanh(mu + sigma * epsilon)`，温度和标准差继续学习。
- 第二项约束确定性输出 `tanh(mu)`，不拿随机动作样本做 MSE。它不是 tanh 后分布的严格数学期望。
- BC 项对独立标准差输出层没有直接梯度；两路共享特征，不能保证标准差间接不变。不会将标准差或有效 α 改为零，也不新增动作速度/角度/位移限制。
- 这是软约束，actor 可以为了 Q/熵目标偏离示教；但不能承诺完全不影响探索。λ 越大，动作均值越难偏离示教。此实验沿用旧 BC10 对照的量级，并非已调优的最佳权重。
- 不采用 Q-filter 来决定是否取消 BC：当前 critic 对未见动作的排序仍不可靠，不能用这个排序给自己解除约束。
- BC 正则本身不解决所有 critic 外推问题，也不能阻止标准差增大。需一起看确定性动作、随机样本、标准差、Q 排序与实机成功率。

设计参考 [TD3+BC 原论文](https://arxiv.org/abs/2106.06860) 中在策略损失加入行为克隆项的思路。本实现保留 SAC 的随机策略与熵项，并非原版 HIL-SERL，也不是直接照搬 TD3+BC。

## 代码和通用入口

- `serl_robot_infra/luoshi_env/stochastic_bc_sac.py`：继承原 SAC，仅扩展 actor loss。
- `serl_robot_infra/luoshi_env/sac_agent.py`：正权重选择随机 BC-SAC；零权重维持原 SAC；旧确定性诊断继续保留。
- `serl_robot_infra/luoshi_env/actor_regularization.py`：按训练分区、动作来源、成功标签选择 BC 标签。
- `serl_robot_infra/luoshi_env/bc_reference_data.py`：加载冻结人工标注及历史训练分区，核验哈希，排除验证／测试和失败回合。
- `serl_robot_infra/luoshi_env/model_inputs.py`：独立 BC 图像和状态经过同一输入变换；BC 图像应用原来的随机裁剪增强。
- `scripts/luoshi_train_sac.py`：通用入口支持 `--bc-actor-weight 10 --bc-source success-human`。默认权重仍为 0，不改变既有任务。`demo` 只约束 demo；`success-human` 加入已准入的成功接管；`human-legacy` 仅用于复现旧实验，可能包含失败回合的人工片段。

通用入口沿用已审核 RL 池，BC 在该批次中加 mask；可能出现本批没有合格 BC 标签，此时 BC 项为零，不报错、不除零。异步入库后刷新标签集合。恢复训练要求保留 BC 权重和标签来源。

独立监督接口使用 `bc_observations`、`bc_actions`、`bc_mask`；批次大小须与 RL 批次一致。只影响 actor BC 项，critic 和温度损失仍使用原 RL 批次。没有这些字段时按原批次中的 `bc_mask` 监督。

## 本次冻结的对照实验

目录：`runs/luoshi_hil/insertion-v5/experiments/sac-stochastic-bc10-after-critic20k-20261123`。

初始化：`critic-demo-fail-default-20261123/checkpoints/step_00020000`。其中 actor 仍为 BC5500；恢复完整 critic、目标网络、优化器和随机状态。与无正则组使用同一个父检查点。

| 项目 | 本轮设置 |
|---|---|
| RL 数据 | demo 19,856 步 + 失败 25,604 步，沿用原冻结分区 |
| RL 批次 | 16：demo 8、失败 8；终局均匀采样，无额外终局配额 |
| BC 批次 | 16：该 RL 批次的 8 步 demo + 另抽 8 步成功人工接管 |
| BC 接管来源 | 历史人工插入标注和历史训练分区的交集：22 回合，10,419 步 |
| BC 权重 | 10 |
| 学习率 | actor 1e-5，critic 3e-4，温度 1e-5 |
| 初始标准差 / 温度 | 0.05 / 0.01，继续学习 |
| 最大标准差 | 5.0，项目原配置；本次未新增限制 |
| discount / tau | 0.995 / 0.005 |
| 熵项 | actor 保留；critic backup_entropy=False，与对照组一致 |
| 图像历史 | 当前帧，单 D405 |
| 更新次数 | 新增 30k，最终累计 step_00050000 |

RL 抽样使用恢复的原 RNG；额外 BC 采样使用单独 RNG，避免改变 RL 抽样序列。接管数据仅给 BC 项，不加入 critic RL 池。失败数据仍通过 RL 损失训练 critic，不能被误称为“没有使用失败数据”。

本实验相对无正则基线增加了 BC 项和对应的成功人工监督，不能据此分别归因“demo BC”与“接管 BC”的贡献。要区分两者需额外消融。

训练命令保存在实验旁的 `sac-stochastic-bc10-after-critic20k-20261123-job.json`。核心入口为 `scripts/diagnose_luoshi_sac_after_critic.py` 的 `--bc-actor-weight`、`--bc-reference-metadata`、`--bc-reference-manifest`；源回合与标注不修改、不复制视频。

## 核验与结果

新增检查覆盖：BC 项仅对动作均值直接施加梯度、随机动作保留、温度和标准差继续更新、零权重等同原损失、空 mask 有限、独立 BC 批次不改变同一参数下的 critic loss、失败及验证集排除。相关 SAC 检查 11 项、参考数据筛选 1 项、模型输入回归 9 项，共 21 项通过；编译检查通过。

新增 30,000 次联合更新已完成，最终累计检查点为 `checkpoints/step_00050000`。`report.json` 状态为 completed。


## 30k 完成后的对照结果

| 指标 | 无 BC 正则 | 本次随机 SAC + BC10 |
|---|---:|---:|
| 专家验证动作 MSE | 0.051618 | 0.002165 |
| 专家验证活跃轴方向错误率 | 39.82% | 13.27% |
| 专家验证过程观测：确定性动作分量平均绝对值 | 0.19314 | 0.01766 |
| 同组观测：pre-tanh 标准差均值 | 1.07389 | 1.00498 |
| 熵温度 α | 0.007629 | 0.007662 |
| 失败训练终局 Q / MSE | 0.32079 / 0.17381 | 0.21833 / 0.06315 |
| 失败验证终局 Q / MSE | 0.13559 / 0.06661 | 0.13091 / 0.04220 |
| 成功验证终局 Q / MSE | 0.91845 / 0.00895 | 0.82521 / 0.04145 |

结论：动作均值漂移被明显抑制，500 更新附近的 MSE 突增没有重现；但初始 BC5500 的方向错误率为 6.19%，本次仍为 13.27%，因此不能宣布优于 BC。成功终局校准也没有全面改善。

**探索保留了，但幅度仍偏大。** 标准差由 0.05 学到约 1.005，并非 BC 把随机性关掉。对 1,520 个固定观测分别重新抽取 32 个随机动作，归一化动作分量平均绝对值约 0.55955，约 6.97% 分量绝对值超过 0.95。该统计是从保存的 `tanh(mu)` 与标准差重新采样计算，不是真机执行记录；也不是米或厘米。不能把确定性动作比较温和等同于随机 rollout 也温和。

**Critic 仍存在未见动作的可疑偏好。** 在 91 个失败验证过程观测上：BC×4 在 83.52% 观测中高于 BC；将 Z 分量设为 −1 的候选在 100% 观测中高于 BC，平均差约 +0.01152。BC 项主要让 actor 不再明显追逐这些评分，并没有直接给这些未见动作提供真实负回报监督。

同一张图及状态 `online-20261123-113605-182750` 第 42 步：BC 动作平均 Q=0.16336，纯 `[0,0,-1,0,0,0]` 为 0.17040，当前 actor 为 0.16245。这里是过程观测，不能仅因来源回合最终失败就断言任意替代动作真实 Q 必须为 0；但也没有实测依据支持大动作更好。

下一步建议：保留这个均值约束，把探索幅度作为独立问题，依据示教各动作轴的尺度检查标准差和熵目标；不直接把标准差降为零，也不直接解除 BC。是否提高实机成功率仍须现场对照评测，本次未操作机器人。

## 图和复现

[六图对照](../runs/luoshi_hil/insertion-v5/experiments/sac-stochastic-bc10-after-critic20k-20261123/bc-comparison.png)；[完整实验页面](../runs/luoshi_hil/insertion-v5/experiments/sac-stochastic-bc10-after-critic20k-20261123/index.html)。

横轴均为新增联合 SAC 更新数，累计 critic 更新数需再加 20,000。左上是专家动作 MSE（对数纵轴），中上是方向错误率，右上是确定性动作幅度；左下是标准差（对数纵轴），中下是失败终局 Q，右下是 critic 对当前 actor 相对固定 BC 动作的平均评分差。最后一项接近零只表示两种动作评分接近，不证明评分正确。

绘图入口 `scripts/compare_luoshi_sac_bc.py --baseline <无正则实验目录> --run <本实验目录>` 会先核对父检查点、源数据哈希、RL 采样数量及最终采样 RNG 状态，确认对照条件一致。数据及代码哈希、BC 独立采样 RNG、参考数据入选步号、检查结果均保存在实验目录。

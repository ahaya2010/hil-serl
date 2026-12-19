# BC与SAC默认配置对齐及后台停训

日期：2026-11-24（Asia/Singapore）。这是新训练默认配置，历史checkpoint按自身元数据恢复，不重写历史结果。

## 已停止的后台任务

用户要求先停止后台更新。原 `sac-currentframe-20261119/training` Learner 已收到 SIGINT 并正常退出，保存 `step_00012802`；状态文件SHA256与metadata一致。停止时324个replay提交保留，没有删除回合、图片或标注。

证据：`runs/luoshi_hil/diagnostics/training-defaults-20261124/stopped.json`。

`--online-utd` 新默认0：不再按每条新增经验自动增加0.25次更新预算。显式启动的Learner仍可在预算内接收经验，但到 `--updates` 指定的预算后退出；这不是自动启动后台训练的开关。本次仅启动新BC，不启动新SAC或真机。

## 新训练配置

| 项目 | 新值 |
|---|---|
| BC隐层 | 512、512、512，tanh激活、LayerNorm、训练dropout 0.25 |
| BC目标 | 动作负对数似然NLL，均值与标准差头都训练 |
| BC学习率 / batch | 3e-4 / 256 |
| SAC Actor隐层 | 512、512、512（用户指定，便于迁移新BC），SAC无dropout |
| SAC Critic | 双Q，每个MLP为256、256 |
| 编码器 | Actor/Critic共用一个编码器参数树；预训练ResNet骨干仍冻结 |
| Actor / Critic / Temperature学习率 | 均为3e-4 |
| γ / τ | 0.98 / 0.005 |
| α | 初值0.01，自动学习；目标熵为−action_dim/2，即6维时−3 |
| critic TD目标的熵项 | `backup_entropy=False`，沿用官方实现；Actor和温度仍有熵优化 |
| SAC batch | 每次更新256条：专家/接管池128、online池128 |
| 终局采样 | 默认均匀，`--terminal-fraction 0`，不额外保留终局配额 |
| Critic:Actor | 2:1，温度与Actor同时更新 |
| 预热 | 默认0，可显式指定critic-only预热步数 |
| Actor BC正则 | 实现保留，默认权重0，不启用 |
| `online_utd` | 0，关闭按新增经验自动追加训练预算 |
| 输入 | 单wrist_left，128×128，当前帧（visual_history=1），no-dq状态子集 |

一次联合 learner step：

1. 新抽256条经验，只更新Critic。
2. 再新抽256条经验，联合更新Critic、Actor、Temperature。

每次子更新均保持池间50:50；不是先抽一次256条重复使用。未激活的优化器不推进Adam计数、不施加旧动量。共享编码器可以在critic-only步骤改变，Actor独有的MLP/动作头不变。

计数必须区分：`--updates`、`--checkpoint-period`、`--publish-period`按learner step计；checkpoint名和`step`按optimizer update计，`learner_step`单独记录。因此无预热的1500个learner step对应3000次Critic更新、1500次Actor和1500次Temperature更新。预热每步只增加1次Critic更新。

## BC迁移与历史兼容

旧BC5500为两层256、MSE，不直接复制到新三层512网络。本次从头训练新BC，仍加载ImageNet ResNet预训练骨干，不加载旧BC策略/优化器。新SAC复制新BC的视觉参数、均值头和NLL已学到的标准差头，随后重新建立Critic、温度和优化器。`--initial-std`仅作为显式覆盖；默认不会再将已学到的标准差重置成0.05。

BC仍采用tanh压缩分布，维持归一化动作[-1,1]的实机接口；精确±1的标签仅在计算log_prob时作数值裁剪。这个有界分布及SAC Actor三层512是本任务选择，并非声称逐字复制官方BC/SAC架构。

原始数据、旧模型及rollout兼容路径保留。旧checkpoint继续按其元数据构造原网络；续训旧SAC须显式 `--cta-ratio 1` 并保留其旧配置。新结构从头初始化，不拼接旧critic20k的独立编码器结构。

旧 `train_luoshi_v5_sac5500.sh` 入口已明确停止并提示新入口，避免误用旧BC5500初始化新网络。普通 `luoshi_session.py train --algorithm sac` 的历史简化路径不再允许新训练；请使用完整的 `scripts/luoshi_train_sac.py`，其中会核验奖励manifest、审核数据和BC结构。旧通用SAC的resume仍读取旧元数据。

## 采集与评测

用户已确认：

- `scripts/luoshi_actor.py` 专用SAC Actor默认 `--policy-sampling stochastic`，从策略分布采样，用于探索。
- 固定checkpoint的 `scripts/rollout_luoshi_v5_bc.sh` 保留 `--policy-sampling deterministic`，使用分布的确定性输出评测。脚本当前加载哪个checkpoint仍以“本批使用”为准，本次不替换默认部署模型。

随机采样概念为 `a=tanh(mu+sigma*epsilon)`；确定性为 `a=tanh(mu)`。标准差会训练，不代表随机动作一定小。本次未连接/上使能或运动机械臂。

## 新BC训练记录

实验：`runs/luoshi_hil/insertion-v5/experiments/bc-nll512-history1-20261124-144929`。

从头训练10000个BC更新，batch256，seed42，每500步保存。使用已审核的扩大示教划分：67条训练、10条验证、10条测试，测试不参与梯度或选模；读取当前有效训练区间。真实输入/步数和哈希写入 `training/data-split.json`、`training/training-config.json`。

选模仍用验证集确定性动作MSE；训练优化目标是NLL，两者含义不同。与旧BC比较时，本次网络、损失、学习率、batch和有效区间均发生变化，不是单因素消融。不能仅凭离线误差宣称实机成功率提升。

完整复现命令保存在实验 `command.json`，训练日志为 `training.log`，最终摘要为 `training/report.json`。新SAC尚未启动。

## 代码与验证

- `serl_robot_infra/luoshi_env/training_defaults.py`：版本化默认值与2:1更新调度。
- `serl_robot_infra/luoshi_env/policies.py`、`learning.py`：BC结构/目标及历史元数据兼容。
- `serl_robot_infra/luoshi_env/sac_agent.py`：共享编码器、新Actor及NLL BC迁移。
- `serl_launcher/serl_launcher/agents/continuous/sac.py`：仅新版本启用严格优化器选择，避免critic-only时推进Actor动量。
- `scripts/luoshi_train_sac.py`：完整SAC CLI、参数/计数/采样记录。
- `scripts/luoshi_actor.py`：采集默认随机，固定rollout入口不变。

验证完成：4项新配置/共享编码器/优化器隔离/迁移测试通过，原BC、相机选择、SAC、正则、采样及Actor–Learner共36项回归测试通过。第一次从stdin组合启动测试导致multiprocessing无法定位`<stdin>`，其中35项通过、进程通信测试未启动；改用正式unittest模块单独复测该项通过。不是训练或机器人运行故障。另通过Python编译和相关shell语法检查。

真实网络的合成batch256集成检查执行了2个learner step：Critic Adam计数4、Actor计数2、Temperature计数2；共享编码器只有一份，BC迁移动作最大误差0，更新指标有限。该检查不使用真机，不保存部署checkpoint。结果：`runs/luoshi_hil/diagnostics/training-defaults-20261124/shared-profile-smoke.json`。

## 训练完成结果

新BC完成10000次更新，共抽样2,560,000条示教transition（有放回），20个checkpoint，保存/恢复一致性检查通过。有效训练数据22724步，验证4027步；未用测试集选模型。

验证集选择的最佳模型：`runs/luoshi_hil/insertion-v5/experiments/bc-nll512-history1-20261124-144929/training/checkpoints/step_00001000`。

| 检查点/数据 | 动作MSE | 活跃轴方向错误率 |
|---|---:|---:|
| 1000步，验证集 | 0.00159653 | 9.15% |
| 10000步，验证集 | 0.00174371 | 11.83% |
| 选定1000步，独立测试3615帧/10回合 | 0.00154174 | 8.11% |

NLL的训练损失可以为负，因为连续分布的概率密度可以大于1，不是负概率。此次目标/架构/学习率/batch均改变，因此并不据此宣称优于旧BC5500。最终10000步不是本轮最佳模型；后续新SAC建议从验证选定的1000步迁移，实机入口仍未切换。测试详情和视觉消融保存在实验`best-test/report.json`，逐帧Actor MSE在`training/framewise/step_00001000/`。

正式SAC保持停止，没有启动新Actor–Learner，也没有发出真机命令。

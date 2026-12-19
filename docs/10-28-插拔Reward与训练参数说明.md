# 完整插拔的Reward、BC和SAC参数说明

> 2026-10-29重装切换：本页保留原阶段的记录、参数与结论；J5换臂形及夹爪/D405重装后，当前采用独立insertion-v4，操作以[公共入口](10-27-插接公共入口.md)和[实习生交接](10-29-插拔任务实习生交接.md)为准。不要复制本页旧数据路径或旧checkpoint到当前实机。

**10月29日BC入口更新：** `luoshi_session.py train`新增`--split`、`--state-input full|no-dq`、`--vision both|none`、`--learning-rate`、`--visual-history`。显式输入选择使用train-only归一化，模型配置保存进checkpoint；8帧视觉历史采用共享RGB编码器和窗口内一致的随机裁剪，训练/部署均只使用过去及当前帧。本页后文默认值表保留原计划基线；本轮实际参数、结果与命令见[BC训练记录](10-29-v3插拔BC训练与验证.md)。SAC超参接口和actor初始化尚未改变。

**纠正监督更新：** 新增`--initialize-from`、`--corrections`、`--correction-fraction`。本轮BC使用3e-5、batch64、48:16混合；这是BC监督配额，不是SAC采样实现，详见[纠正BC结果](10-29-接管纠正BC微调与验证.md)。

10月29日ZED移位后，当前采集配置与数据目录已切到insertion-v3，见[更新说明](10-29-ZED移位裁剪与入口核验.md)。本页reward与训练参数语义不因裁剪变更而改变；不把v2图像混入v3训练。

适用：`scripts/luoshi_session.py` 公共入口；2026-10-28核对参数，2026-10-29操作目录更新为insertion-v3。实际训练与online命令见[公共入口第4节](10-27-插接公共入口.md#4-从示教到训练再到online)，训练至少需要2条独立成功demo；本轮已有v3候选checkpoint（8帧视觉历史、无dq、第2000步），数据与实机验收范围见公共入口。配套[完整实施计划](10-28-完整插拔BC与人在环训练计划.md)。表中的“当前”是实际调用链，“建议”是待实现/试验的配置，不能当作已经生效。

## 1. 先区分0/1、0.7、0.97

**0/1是奖励值；0.7是另一个示例里的分类阈值；0.97是当前公共SAC的折扣。三者不是同一个参数。**

原USB任务在 `examples/experiments/usb_pickup_insertion/config.py` 的 `reward_func` 中使用 `sigmoid(classifier(obs)) > 0.7`，还同时要求一个状态条件满足。分类概率超过阈值后转换成整数0/1；0.7不是奖励乘数，也不是学习率。[上游源码](https://github.com/rail-berkeley/hil-serl/blob/main/examples/experiments/usb_pickup_insertion/config.py)。该示例的discount是0.98，但**当前珞石session不经过这个实验配置**，改它不会改变当前采集或训练。

珞石当前没有加载成功分类器。`luoshi_env/session.py`接收人工y/f/x/q，`luoshi_env/episodes.py::episode_rows`生成下表：

| 情况 | reward | 最后一步done / mask | 当前训练处理 |
|---|---|---|---|
| 非终局步 | 0 | false / 1 | 正常转移 |
| 完整插入再拔出，y | 仅最后一步1 | true / 0 | 成功，纯人工demo可进入专家池 |
| 任务失败，f | 全部0 | true / 0 | 已完成失败，可用于SAC |
| x/q/异常 | 0 | true / 1（截断） | 保留记录，当前训练排除aborted |
| 到达seconds上限 | 0 | true / 1 | unlabelled，当前训练排除 |

这不是每一步识别是否插入，也不是每个人工接管步都奖励1。一次人工辅助成功只有回合末1，不能让policy导致失配的动作得到额外人工“正标签”。接管来源和reward分开记录，来源不改变物理奖励定义。

intervention_buffer为保存非连续片段，将每条存储的done设true；**训练bootstrap仍看mask**，非终局纠正的mask为1。不要把存储边界当成环境失败/成功。后续序列模型和n-step计算必须用原始回合顺序及terminated/truncated。

BC只使用观察和专家动作做监督，**不会因为调gamma、reward或0.7而改善**。首先解决视觉输入、示教覆盖、时序和监督采样。

## 2. 完整插拔的奖励方案

首轮保持人工整回合reward：对准→实际插入→拔出至约定结束位置→停稳，才按y。没插入过的“已经在外面”不是成功；只插入未拔出也不是完整成功。需要操作者使用一致的结束条件，评估单独记录插入成功与完整循环成功。

暂不加入夹爪惩罚（当前固定夹持）、接管惩罚、每步负奖励或仅凭TCP位置的自动成功。这些都会改变优化目标，应单独版本化再做对照，不能顺手套用Franka示例。

未来自动reward分两步：先收集按回合隔离的插入/未插入、完成/未完成样本，覆盖仅对准、浅插、遮挡和初始已在外面等困难负例；再建立因果状态机或时序分类器，记住本回合确实插入过。单帧“拔出图像”容易把起点判成功。阈值由独立验证集上的精确率/召回率和逐回合误报率确定，不固定抄0.7；首先影子运行与人工标签比较，初期不让分类器自动结束回合。

若以后使用阶段奖励、n-step或势函数塑形，保留原始人工终局真值，另存reward_version，统一重算所有训练池；不把不同reward版本静默混训。当前先用明确的终局0/1和更合适的折扣做基线，再判断稀疏信用传播是否仍是瓶颈。

## 3. 折扣与20Hz时间尺度

SAC当前Bellman目标（backup_entropy=false）为：

`target = reward + discount × mask × min(Q_target(next_obs, next_action))`

源码：`serl_launcher/serl_launcher/agents/continuous/sac.py::critic_loss_fn`。珞石 `policies.py` 调 `utils/launcher.py::make_sac_pixel_agent`，实际discount默认**0.97**；不能误读更底层SAC.create的0.95为公共入口实用值。

按20Hz，未来T秒的终局奖励影响乘 `gamma^(20T)`：

| gamma | 10秒后 | 20秒后 | 40秒后 | 约1/(1-gamma)对应秒数 |
|---|---:|---:|---:|---:|
| 0.97（当前） | 0.00226 | 0.00000511 | 0.0000000000261 | 1.67 |
| 0.99 | 0.134 | 0.01795 | 0.000322 | 5 |
| **0.995（首个候选）** | 0.367 | 0.135 | 0.0181 | 10 |
| **0.997（较长回合对照）** | 0.548 | 0.301 | 0.0904 | 16.67 |

当前首条约20.75秒，0.97会使早期动作对应的末尾奖励极弱。建议先0.995，对经常40秒以上的回合对照0.997；不是越接近1越好，较大折扣也放大bootstrap误差和估值不稳定。若接近120秒，0.995/0.997分别只剩约0.00000596/0.000739的终局权重，不能仅调这两个数便保证长回合可学；需缩短无意义等待或处理时序/信用传播。表中“有效秒数”是近似尺度，不是硬截止时间。

不为调折扣改变20Hz控制频率；控制频率改变意味着数据、动作速度解释和时序契约都要重新核对。

## 4. BC参数

| 参数 | 当前值与位置 | 推荐起点/调整方式 | 作用 |
|---|---|---|---|
| 更新数 | CLI `--updates`默认2000，learning.py | 2000诊断，最多先到5000；按验证选择checkpoint | 梯度更新次数，不是episode数量或epoch |
| batch | `--batch-size`默认32 | 64 | 每次抽取transition数；数据少时过大不等于多信息 |
| 保存间隔 | `--checkpoint-period`默认500 | 500 | 记录曲线和保留早期候选 |
| seed | `--seed`默认42 | 42、43 | 模型/采样随机性；固定split，不随seed改测试集 |
| 学习率 | BCAgent.create默认3e-4；公共policies.py未传覆盖 | 3e-4，必要时1e-4对照 | 优化步长，不是机械臂速度 |
| loss | policies.py显式mse | 保持MSE基线 | 模仿连续6D动作；不使用reward |
| encoder | `--encoder`，缺省resnet-pretrained | 保持预训练ResNet10先比较输入 | 降低小样本视觉学习难度；不承诺自动泛化 |
| MLP/dropout | policies.py：[256,256]、tanh、LayerNorm、dropout0.1 | 首轮不扩网络 | 头部容量与正则化 |
| 图像增强 | make_batch_augmentation_func，随机crop padding4 | 保持轻度平移；新亮度增强须对照 | 减少固定像素记忆，不能裁掉孔口或大幅改几何 |
| 模型状态 | 当前完整23维q/dq/TCP/rot6 | 主候选去dq→16维；train-only缩放 | 阻断速度捷径，保留控制状态 |
| 历史 | 当前单帧 | 有循环歧义时8帧对照，必要时GRU | 区分接近/退出和过去是否插入；只用因果信息 |
| 专家采样 | 当前纯demo | 纠正阶段demo:审核纠正=3:1起步，再对照1:1 | 纠正闭环状态分布；不能混入policy动作作专家标签 |
| validation | 默认约20%成功demo按回合抽；可指定ID | 固定28/6/6及test排除 | 抑制相邻帧泄漏，test不用于选模 |

当前只有更新数/batch/保存/seed/encoder/validation/resume是CLI选项；其余须P0/P1接入配置。原始数据继续保存23维，不用删dq文件。单帧与带历史模型的比较必须使用各自一致的训练/部署输入。

每轴MSE与6轴求和不同：当前BC训练日志mse/actor_loss是6轴平方差求和再平均；验证normalized_action_mse按6轴再平均。不能拿两个数字直接判断train/validation差了6倍就是过拟合。

## 5. SAC参数

| 参数 | 当前实际值/位置 | 建议首轮与调节条件 |
|---|---|---|
| discount/gamma | launcher.make_sac_pixel_agent=0.97 | 显式0.995；长回合对照0.997 |
| reward_bias | 同函数默认0.0，SAC.update每步加 | 保持0，不偷偷加时间惩罚；非零将改变每步收益 |
| reward scale | 当前无公共缩放参数，0/1原样 | 保持1；先查奖励语义而非扩大数值 |
| actor/critic/temperature学习率 | SAC.create三者均3e-4 | critic3e-4；actor首选1e-4温和微调；温度先3e-4，波动明显再降 |
| temperature_init（alpha） | launcher显式1e-2 | 首轮保持0.01；alpha是熵系数，不是成功阈值 |
| target_entropy | None→负动作维数/2；当前6维为-3 | 先-3；改变探索/分布须单独对照 |
| backup_entropy | launcher显式false | 保持false；actor目标仍包含熵项，不等于关闭所有熵优化 |
| target更新tau | SAC.create默认0.005 | 保持；小则target更慢，大则更快跟随估值波动 |
| critic ensemble/subsample | 2 / None | 保持双Q取最小基线 |
| batch | 公共CLI默认32 | 64；显存允许后试128，不直接照搬其他入口256 |
| 专家:在线采样 | 当前50%主buffer+50%(demo+纠正) | 改为50%纯online+25%demo+25%审核纠正；缺纠正时50/50 |
| critic:actor更新次数 | 当前每次agent.update同时更三网络，相当于1:1 | 先1:1；critic不稳先查数据/目标，不盲目高UTD；以后对照2:1 |
| 更新/新增transition数 | 当前无在线UTD调度，只有指定updates | 批次约0.2–0.5起步，记录分母；不是batch采样条目总数 |
| critic预热 | 公共train未实现阶段控制 | 迁移BC后actor冻结，500–1000次critic-only作为候选起点 |
| checkpoint选择 | 当前仍按验证动作MSE给best名称 | SAC用闭环自主成功/接管/时间选模；MSE只作诊断 |
| 实机动作采样 | CheckpointPolicy.propose使用argmax=True | 首轮继续确定性，不加入随机动作；这与原版随机SAC rollout不同 |
| resume | 同算法、同契约恢复state/optimizer等 | 下一批SAC恢复SAC，不能恢复BC；新的超参必须显式记录/核对 |

来源：`serl_robot_infra/luoshi_env/policies.py`、`learning.py`，`serl_launcher/serl_launcher/utils/launcher.py`，`serl_launcher/serl_launcher/agents/continuous/sac.py`。另一入口 `examples/train_rlpd.py` 有critic-to-actor多次更新及网络发布；不能据此声称当前 `luoshi_session.py record` 也在异步训练。

SAC更新要同时看critic loss/TD误差、Q分位数、actor loss、alpha、熵/动作std、归一化动作饱和率和实际rollout。当前单次终局奖励、无reward_bias且无熵backup时，理想折扣回报在0到1间；持续很大的正负Q提示估值问题，但函数逼近输出可以暂时超界，不能简单硬裁Q当成修复。所有指标有限不等于策略正确，必须闭环验证。

## 6. 参数配置和调优顺序

建议新增独立训练配置（**尚未实现**），由公共CLI读取而非改全局默认。最低字段包括模型输入选择、历史/归一化、BC和SAC优化器、discount、alpha/entropy、reward_version、各池配额、actor初始化来源、critic预热、split清单和seed。checkpoint保存完整解析配置及哈希；恢复后逐项核对，禁止新代码默认值悄悄改变旧模型语义。当前metadata主要保存model/contract/split，尚不足以记录任意新增超参。

按以下顺序调，不一次扫所有组合：

1. 数据标签与因果对齐、固定分集、图像可见性。
2. 无dq/视觉依赖对照；确认完整循环是否需要历史。
3. BC学习率/停止位置，验证真实闭环而非只追低MSE。
4. 正确使用人工纠正；初始SAC actor继承/蒸馏验证。
5. gamma时间尺度、采样比例、少量critic预热。
6. actor学习率、batch与更新预算，再考虑熵和critic更新比。

一次改变一个主要因素，保留旧checkpoint并对照相同开发起点。不要用classifier阈值修BC、用更多updates修观测歧义，或将辅助成功当作自主成功。

## 7. 已核对和未核对

已逐项读取当前调用链，核对CLI帮助、0.7示例来源、实际0.97折扣、reward/mask/done、1:1采样代码、BC仅demo、argmax部署与BC/SAC恢复限制；用本机Python重新计算折扣表，并重新核验首条v2的实际replay终局奖励。本次没有修改这些参数。

待实现和试验：训练配置入口、无dq及历史、三分集过滤、显式纠正采样、SAC actor初始化、critic预热与闭环选模。没有把建议值冒充已运行结果。

[完整实施计划](10-28-完整插拔BC与人在环训练计划.md) · [公共入口](10-27-插接公共入口.md) · [总目录](luoshi-work-index.md)

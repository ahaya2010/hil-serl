# Actor 加入 BC 正则的 30k 对照实验

## 实验目的

上组恒零动作采样噪声、有效alpha=0时，actor仍受Q梯度驱动输出大动作。本轮从同一个BC5500重新初始化，增加人类动作BC正则，检验是否能抑制确定性动作均值漂移。不是接着已经漂移的30k模型继续训练。

本轮是确定性actor-critic+BC诊断，不是未经修改的最大熵SAC。动作采样噪声和有效alpha均维持0，保留训练dropout与图像增强。相对上一轮仅增加BC监督项，既有critic结构、TD目标、预热优化器计数行为不同时调整。

## Actor损失与监督来源

`L_actor = -mean(Q(s, tanh(mu(s)))) + 10 * L_BC`

`L_BC = sum(mask * mean_axis((tanh(mu(s))-recorded_action)^2)) / max(sum(mask), 1)`

- 固定权重10是首组试验值，不声称最优，也不直接照搬论文权重。
- mask只选人工训练池内、action_source=human的专家示教/人工接管记录。
- online中的策略动作、hold动作、验证和测试数据不作为BC标签。
- 用录制的人工动作监督，不用BC5500预测当伪标签；BC5500只提供初始化。
- 使用同一混合batch，不新增抽样，不改变随机数序列。两池仍各50%；若online半批中也抽中符合资格的人工接管记录，它同样可提供BC监督，因此实际BC有效行比例可大于50%。BC误差按有效行数归一化。
- BC约束的是动作均值，不训练方差头。日志分别记录q_loss、bc_mse、bc_weighted_loss、bc_weight、bc_fraction、actor_loss。

## 其他配置

与零噪声实验相同：单D405当前1帧；冻结67条demo与103条online训练，10条demo及6条online验证；batch16，两池各50%，每池终局保留25%；前500步critic预热、29500步actor+critic，总计30000步；seed43、actor学习率1e-6、critic学习率3e-4、gamma0.995、tau0.005。

无新数据混入，不发布参数至机器人，不停止现有Actor–Learner，不替换默认BC部署。

## 实现与复现

- `serl_robot_infra/luoshi_env/actor_regularization.py`：人工资格mask、按人工行归一化的动作MSE。
- `serl_robot_infra/luoshi_env/deterministic_sac_diagnostic.py`：Actor损失增加BC项，权重0保持旧目标。
- `serl_robot_infra/luoshi_env/sac_agent.py`：恢复checkpoint中的权重，拒绝非法值或不支持的算法组合。
- `scripts/luoshi_train_sac.py --deterministic-ablation --bc-actor-weight 10`：构造训练mask、保存权重；本轮仅离线诊断，不启用serve。
- `tests/test_luoshi_deterministic_sac.py`：零噪声及BC梯度、忽略策略标签、空mask、损失分解、冻结方差和温度等检查。

实验总目录：`runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/`。
完整命令在`command.json`，数据依然使用原终局增采实验的冻结inputs。新模型在`training/checkpoints/`。metadata自动标记diagnostic_only=true、deployable=false。

## 完成状态

训练已完成30000步，32个检查点保存并通过哈希验证。全部29500次Actor更新的权重、BC资格比例和损失分解检查通过；BC5500初始化动作误差0，源代码哈希保持一致。旧持续SAC未停止，未连接机器人。

## 对比结果

同一320个专家验证观测；速度另取固定40个专家验证过程观测，表示三轴合成平移指令，非实机测量。

| 指标 | BC5500初始化 | 零噪声无BC，30k | 本次BC权重10，30k |
| --- | --- | --- | --- |
| 动作MSE | 0.002184 | 0.711427 | 0.002176 |
| 活动轴方向错误率 | 6.19%（7/113） | 9.73%（11/113） | 15.04%（17/113） |
| 接近边界的动作分量比例 abs(a)>0.95 | 0% | 52.19% | 0% |
| 平均合成平移指令 mm/s | 5.53 | 168.61 | 6.76 |

活动轴定义为示教动作分量绝对值>0.05。方向错误率分母只有113，不能当作任务成功率。

在188个历史实机观测上，BC平均合成指令7.28 mm/s，零噪声无BC组168.50 mm/s，本组7.82 mm/s。大动作漂移明显受抑制，未通过修改机器人速度限制实现，而是Actor输出本身恢复到示教量级。

| 本轮步数 | 动作MSE | 说明 |
| --- | --- | --- |
| 500 | 0.002184 | 仅critic预热，Actor不变 |
| 1000 | 0.002618 | 上组同期0.050908 |
| 5000 | 0.002305 | 上组同期0.373024 |
| 10000 | 0.002259 | 没有持续放大 |
| 16000 | 0.002159 | 接近BC |
| 22000 | 0.002147 | 本轮验证MSE最低，方向错误率16.81% |
| 30000 | 0.002176 | 完整预算终点 |

最低验证MSE仅比初始BC低约1.72%，30k约低0.39%，没有多种子置信区间，不能声称稳定超越BC。22000检查点是按验证MSE选出，未查看测试集选模型，也未进行实机成功率评测。

### 不是所有指标都改善

30k活动帧MSE 0.004888，初始BC为0.004784（略差）；低幅度/停稳帧MSE 0.000870，初始为0.000933（略好）。因此总MSE的小幅下降主要来自低幅度帧，不能宣称插接运动更好。方向错误率也高于BC，需要保留这一负面证据。

### Critic终局拟合也改善，但泛化仍需更多失败验证

| 30k终局Q均值 | 零噪声无BC | BC权重10 | 目标 |
| --- | --- | --- | --- |
| 训练成功118条 | 0.98773 | 0.99541 | 1 |
| 训练失败52条 | 0.10539 | 0.00095 | 0 |
| 验证成功15条 | 0.99179 | 0.99623 | 1 |
| 验证失败1条 | 0.77672 | -0.04047 | 0 |

本轮critic对自身动作仍有90%的40个验证观测评分高于BC，但平均差仅0.000818；被评分的动作现已接近人工量级。这个“自身动作”比较不能代替大动作排序检查。

另用固定的原始SAC 30000步大动作候选，与BC5500动作在同一观测下比较，当前BC10实验30000步Critic结果如下（两Q头取均值，与Actor的Q目标一致）：

| 观测组 | 大动作Q高于BC动作Q | 平均Q差（大动作减BC） |
| --- | --- | --- |
| 示教验证观测40个 | 40/40（100%） | +0.026742 |
| 历史实机观测188个 | 188/188（100%） | +0.058921 |

这些固定大动作候选对应平均平移速度分别约76.60和72.59 mm/s；当前BC10 Actor对应为6.76和7.82 mm/s。证据来自`comparison.json`的`action_probes`，其中`old_sac30000_*`才是固定大动作比较，`own_action_*`是当前Actor动作比较。历史实机观测仅为诊断样本，不另称为独立测试集。

因此，**终局拟合改善，但对这些大动作候选的偏好仍然存在**。BC项只直接作用于Actor损失，Critic仍使用TD损失，没有新增OOD惩罚；Actor动作变小不能说明Critic排序已修复。终局结果与Actor留在数据附近后自举目标更稳定的解释相容，但尚未独立验证这一因果机制。验证失败只有1条，不足以估计失败泛化能力；候选Q差也不是实测回报差或成功概率差。

## BC项确实生效

全程实际BC有效行比例平均66.98%，范围50%–100%；这是online半批也可能包含合格人工接管动作导致，池间仍严格50/50。

最后1000次Actor更新均值：q_loss=-0.183138，人工BC MSE=0.000962，加权BC项=0.009620，总Actor loss=-0.173518。检查全部29500次更新均满足总损失=Q项+BC项。**损失数值比例不等于梯度强度比例**，不能因为BC项数值较小就断言约束较弱。方差头与温度参数/优化器继续保持不变，未恢复熵学习。

## 结论与下一步

BC正则对“抑制错误Q评分驱动的大动作漂移”有效，本轮已将动作尺度拉回BC附近。它尚未证明带来更好的插接策略：活动帧误差与方向错误率没有优于BC，实机成功率没有测。

后续可用相同新数据做纯BC微调对照，再比较不同BC权重，区分示教再拟合与Q优化的收益；同时继续检验critic的候选排序和失败覆盖。当前仅完成本轮权重10实验，不自动启动额外训练或修改默认部署。

## 文件与模型入口

- [实验页面](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/index.html)
- [BC尺度的验证曲线](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/bc-focused.png)
- [所有标准差/BC对照曲线](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/std-comparison.png)
- [Actor损失分解](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/bc-loss-components.png)
- [完整对比数值](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/comparison.json)
- [训练报告](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/training/report.json)
- [22000检查点](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/training/checkpoints/step_00022000)
- [30000检查点](../runs/luoshi_hil/insertion-v5/experiments/sac-zero-noise-bc10-terminal25-bc5500-20261121/training/checkpoints/step_00030000)

检查点均为诊断用途（diagnostic_only=true、deployable=false），没有替换现用BC5500。

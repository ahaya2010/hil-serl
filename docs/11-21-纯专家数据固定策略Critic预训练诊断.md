# 纯专家数据固定策略Critic预训练诊断

2026-11-21。用户确认：只用纯人工成功demo训练，online只做评估。目的为区分critic更新不足与actor持续追逐价值外推误差。

## 范围与配置

- 沿用上一轮冻结数据划分：67条纯人工demo用于训练，10条demo验证，10条原BC测试集不使用。专家训练前缀共19856步。
- 所有109条online回合只用于只读评估，不参与梯度、采样或归一化统计拟合。它们在原实验中分为103训练/6验证，但在本实验中均是未用于训练的评估数据，报告保留原组名以便追溯。
- 沿用已冻结视觉奖励前缀：首次分类器触发处reward=1、done=True、mask=0；不重标、不重跑分类器、不修改源buffer。所有训练demo有成功终局，所以训练中没有失败终局监督。
- 从原实验step_00000000初始化：actor为BC5500，critic编码器来自BC，Q头全新；随机种子43，当前单帧D405，输入及架构不改。
- 固定actor和temperature的参数及完整优化器状态。诊断专用实现恢复未激活优化器状态，避免再次产生Adam计数误推进；生产SAC代码不改。
- 每批16条，4条专家终局＋12条专家过程样本，均有放回采样。本次没有两池50/50，因为用户明确选择只用专家；终局比例25%保持与上轮一致。
- critic学习率3e-4、gamma=0.995、tau=0.005、backup_entropy=False；固定策略分布保留BC迁移后的std=0.05，不是把所有训练采样强制为确定性均值。
- 固定策略训练到20000次critic更新；检查0、500、2000、5000、10000、20000步。
- 每个非零检查点独立解冻actor/critic/temperature继续500步。各解冻分支从同一BC actor及未推进的actor优化器开始，使用相同分支数据随机数和模型随机数；不会把解冻后的actor反馈到主critic预训练分支。

## 检查内容与边界

1. 成功demo训练/验证终局Q，以及未参与训练的online成功/失败终局Q。
2. 与此前相同的1118观测、22种固定候选动作：Q差、双Q取min后的排序、BC动作处梯度方向。已记录动作与缓存逐项一致性检查。
3. 每个检查点核对actor/temperature参数与优化器完全未变。
4. 短程解冻后在固定320个专家验证观测上记录动作MSE、方向错误率与参数漂移。
5. 检查点标记`diagnostic_only=True, deployable=False`；没有实机调用或部署命令。

纯成功数据不能直接教会critic失败终局为0；若成功拟合改善而online失败仍高估，不能把这简单解释为步数仍不足。固定策略只解决目标策略不断变化的问题，不创造缺失的动作反馈。候选Q和梯度也不等于已知的反事实实机回报。

## 入口与产物

实现：[diagnose_luoshi_critic_pretraining.py](../scripts/diagnose_luoshi_critic_pretraining.py)。

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/luoshi_python.sh -B scripts/diagnose_luoshi_critic_pretraining.py \
  --source runs/luoshi_hil/insertion-v5/experiments/sac-terminal25-bc5500-20261120-172223 \
  --output runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121
```

输出目录必须不存在，避免覆盖已有结果。复跑时选择新输出目录。

产物根目录：`runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121/`。

- `config.json`、`data-audit.json`：配置、脚本哈希及逐回合训练/评估身份。
- `metrics.jsonl`、`progress.json`：训练日志与阶段。
- `evaluation.json`、`scores-*.npz`：固定策略各检查点的终局与候选评估。
- `unfreeze.json`：各预训练长度对应的短程解冻结果。
- `critic-checkpoints/`、`unfreeze-*-checkpoints/`：非部署诊断状态。
- `report.json`：全部完成后汇总。

## 完成结果

实验已完成，主分支20000次critic更新，5个独立解冻分支各500次更新。固定阶段actor验证MSE始终为0.00218432，参数及完整优化器未变。全部11个checkpoint文件哈希核验通过，online排除检查通过。`summary.json`的`passed`表示实验完整性检查通过，不表示策略通过实机验收。

| critic预训练步数 | 专家验证成功终局Q（目标1） | online失败终局MSE（目标0） | 随后解冻500步的动作MSE | 解冻后方向错误率 |
| --- | --- | --- | --- | --- |
| 500 | 0.90787 | 0.52948 | 0.01799 | 6.19% |
| 2000 | 1.05376 | 0.56915 | 0.01849 | 6.19% |
| 5000 | 1.04055 | 0.47754 | 0.01916 | 9.73% |
| 10000 | 0.95300 | 0.29278 | 0.01876 | 9.73% |
| 20000 | 1.00862 | 0.15295 | 0.01922 | 12.39% |

动作MSE采用固定320个专家验证观测，方向错误率分母为其中113个显著非零动作分量；它们不是实机成功率。

### 终局拟合改善，但平均值会掩盖误差

20000步时，67条训练demo成功终局Q均值1.00825，MSE为0.000125；10条验证demo成功终局Q均值1.00862，MSE也约0.000125。成功终局确实学得更准。

53条online失败终局Q均值虽为0.00354，但这是正负误差抵消：按双Q均值统计，范围−0.41483至0.93802，13条大于0.25、26条小于−0.25。按两个Q头统计的RMSE仍为0.39109，不能说失败已准确识别。本次训练没有失败终局监督，这部分只是未见数据的泛化评估。

### 候选动作排序没有随训练长度修复

五个非零检查点，在40个专家验证过程观测和188个既有实机rollout策略观测中，critic均把固定的旧SAC30000候选排在BC候选之上（100%）。这些旧SAC大动作已被现场反馈为插接效果差，但本诊断未执行新的反事实实机测试。

20000步时，SAC30000候选相对BC的平均Q优势分别为0.13985和0.14957；双Q取min后的排序也相同。BC动作处梯度指向SAC30000候选方向的比例同样为100%。把BC动作直接放大4倍，在专家验证观测中也有87.5%获得更高平均Q。这说明问题不只是某个旧策略的名字或某一条曲线。

这些观测来自相邻视频帧，并非独立实机试验；不能把百分比当作任务成功率。

### 对“是否只需更多critic步数”的结论

增加步数改善了终局校准，却没有消除对不良候选的偏好。五个短程解冻分支，500步后的动作MSE均升到0.018–0.019，约为初始BC的8–9倍；20000步预训练没有比500步预训练降低动作漂移。

因此，在本次固定数据、架构、奖励和优化设置下，“先把critic训练到20000步就能解决actor大动作”不成立。成功终局拟合准确，不代表过程状态下不同动作的相对价值正确。纯专家数据对示教附近动作提供约束，对远离示教的候选缺少真实结果；自举目标仍可在这些动作上外推失准。单帧状态信息是否不足仍是待验证因素，不能凭这次实验断言是主因。

本次没有与旧混合数据实验构成只改变一个因素的比较：训练池及优化器冻结方式也不同；结论主要依据本次五个受控分支的对照。后续建议分别检验加入失败/接管数据、对actor增加示教约束或对critic增加保守价值约束，保持相同评估集，不直接把本次诊断模型用于真机。

## 结果入口与复核

- [训练与解冻曲线](../runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121/critic-pretraining.png)
- [最终核验及数值表](../runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121/summary.json)
- [完整训练报告](../runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121/report.json)
- [失败终局误差细节](../runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121/failure-calibration-detail.json)
- `audit.log`保留本次完整标准输出；`metrics.jsonl`保留每100步训练指标。

汇总与完整性核验可重新执行：

```bash
bash scripts/luoshi_python.sh -B scripts/summarize_luoshi_critic_pretraining.py \
  --run runs/luoshi_hil/insertion-v5/experiments/critic-expert-only-bc5500-20261121
```

两份新增脚本已完成语法检查，训练和汇总均正常退出。没有修改生产SAC、源buffer、部署默认值或机器人控制代码，也没有停止原训练任务。所有新增检查点明确为`diagnostic_only=True, deployable=False`。


# 逐帧 Q 差、Policy 图像敏感性、v5 训练视图

记录日期：2026-11-24，Asia/Singapore。离线评估，没有连接机器人，没有执行构造大动作，没有启动新训练或更换部署策略。

## 1. 页面及实验范围

- [我的指标](http://127.0.0.1:39207/my-metrics)：独立栏目；原 SAC 损失、终局诊断和数据页面保留。
- [critic20k 全逐帧报告](../runs/luoshi_hil/insertion-v5/experiments/critic20k-framewise-20261124/index.html)
- [随机 SAC＋BC10 最终检查点全逐帧报告](../runs/luoshi_hil/insertion-v5/experiments/sac-bc10-framewise-20261124/index.html)
- [BC5500 与 SAC 图像遮挡敏感性](../runs/luoshi_hil/insertion-v5/experiments/policy-occlusion-20261124/index.html)
- [实际裁剪清单与旧视图备份](../runs/luoshi_hil/insertion-v5/experiments/idle-view-applied-20261124/report.json)

本次固定使用 `critic-demo-fail-default-20261123/split.json` 和 `data-audit.json` 中的 **10 条 demo 验证回合、3,365 个 transition**，全部逐帧计算，不再抽每回合32步。此前原始 BC 验证视图是4,213步；当前critic实验采用插入成功前缀和冻结的训练起点，因此数量不同。没有将验证集加入训练，没有使用测试集，本次结果也没有应用今天新发布的裁剪视图，保证两个模型使用相同输入。

模型输入仍是腕部 RGB 图像和机器人状态（no-dq、当前1帧）；固定同一观测，只替换动作。构造动作由用户确认：归一化 `[0,0,-1,0,0,0]`，是world坐标系负Z分量，不是自动复位的法兰负Z。

检查点：

| 名称 | 路径（相对 v5/experiments） | state.msgpack SHA256 |
| --- | --- | --- |
| critic20k，actor固定BC5500 | critic-demo-fail-default-20261123/checkpoints/step_00020000 | 72b276a4b6630c80ef9659d068cefc7f00f983195310310518a8773b2207bbb4 |
| 随机SAC＋BC10，20k预训练后联合30k | sac-stochastic-bc10-after-critic20k-20261123/checkpoints/step_00050000 | 82b2c4a354254c2fc6f25bb2f46158421809c686afe5c79fa5587a827047c96b |

## 2. 三张图怎么读

横轴：按冻结审计顺序拼接的验证帧序号0–3364。灰色竖线分隔回合；`frames.csv`提供每一点的原始episode和step，不是训练update数。

1. 在线critic：`mean(Q1(s,a_demo),Q2(s,a_demo)) − mean(Q1(s,a_large),Q2(s,a_large))`。
2. 目标网络：同样计算，但参数改为`target_params`。
3. Actor：确定性输出`tanh(loc)`与示教动作的6轴归一化MSE，即六个平方误差的平均。对于压缩高斯策略，这里是部署的确定性动作，不是随机采样动作。

**第二张是目标网络的价值估计，不是TD训练目标。** TD目标还涉及实际奖励、终止mask、下一观测和下一动作；未执行构造大动作时，没有它真实的下一观测，不能把当前帧的目标网络分数叫作该动作的真实TD目标。

**Q差为正表示模型更偏好这条示教动作；并非越大越好。** 一对动作的相对排序不能替代绝对值校准，更不能证明所有状态下该固定候选都更差。不同Q整体尺度也会改变差值。保留原来的终局误差、loss和异常日志。两个Q头的最小值复核得到相似排序，不是取平均造成的现象。

| 检查点 | 在线Q差均值 | 在线Q差>0帧占比 | 目标网络Q差均值 | 目标Q差>0占比 | Actor全帧MSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| critic20k / BC5500 actor | -0.006692 | 21.81% | -0.004405 | 28.47% | 0.00188046 |
| SAC＋BC10，累计50k | -0.014019 | 4.19% | -0.014232 | 4.31% | 0.00190352 |

critic20k中在线网络的示教Q均值为−0.687557，大动作Q均值为−0.680865；SAC后分别为0.310903和0.324922。这里包含过程步，不是仅终局。critic20k的负值也说明不能仅看排序而忽略绝对值校准。

结论：BC软约束后actor接近示教，并没有同时修复这组候选动作的critic排序。当前结果仍不能证明SAC优于BC的真机成功率。全帧MSE与此前320帧小样本指标分母不同，不应直接对比成“训练改善”。

### 今后的记录接口

共用模块：`serl_robot_infra/luoshi_env/framewise_evaluation.py`。

- `record_checkpoint_metrics`：保存固定验证视图全部帧的图、NPZ、CSV和报告。
- 新启动的 `scripts/diagnose_luoshi_critic_failures.py`、`scripts/diagnose_luoshi_sac_after_critic.py`、`scripts/luoshi_train_sac.py` 在保存评估检查点时生成三张图。
- `serl_robot_infra/luoshi_env/learning.py` 的BC入口生成actor逐帧MSE；BC没有critic，因此不伪造两张Q图。
- SAC常规小样本指标保留，另保留完整demo验证视图生成逐帧图；数据仍仅用于评估。
- 结果放到实验的 `framewise/step_*/` 或 `training/framewise/step_*/`，看板自动发现。额外推理和绘图发生在保存检查点时，不是每次梯度更新。
- 已在运行的旧Python进程不会热更新代码；其行为保持不变。页面刷新也不会重新跑网络，显示的是所选检查点已经完成的离线评估。

独立重算本次critic实验（输出目录必须是新的）：

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/luoshi_python.sh -B scripts/evaluate_luoshi_framewise.py \
  --source runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123 \
  --checkpoint runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123/checkpoints/step_00020000 \
  --buffers runs/luoshi_hil/insertion-v5/replay \
  --output "runs/luoshi_hil/insertion-v5/experiments/framewise-$(date +%Y%m%d-%H%M%S)"
```

## 3. BC5500 / SAC Policy 热力图

选取验证集前三条回合各15%、65%、末尾三个位置，共9张真实模型输入。它们覆盖较远接近、贴近接口和插入附近；百分比抽样不是人工精确阶段标签。

采用图像遮挡敏感性：固定机器人状态，用16×16窗口、步长8遮挡128×128模型图像，记录确定性动作输出的MSE变化。分别用局部模糊图和图像均值填充作为两组对照。同一帧、同一种填充的BC/SAC图共享色标；跨帧色标不同，需要看色条数值。该方法参考[Zeiler与Fergus的遮挡敏感性分析](https://arxiv.org/abs/1311.2901)。

这里没有把特征激活冒充识别概率。仓库ResNet预池化输出有`stop_gradient`，直接对原输入求梯度会被截断，故采用不依赖反向梯度的遮挡实验。评估的是完整policy对图像的依赖，而不是单独ResNet的语义分类。

查看三组图可见：夹爪/插头、金属面板上下边缘和部分背景也有较强响应，母口并非唯一热点。中间母口是现场目标，但**这9张图不足以证明网络已稳定识别中间口，也不能凭邻近区域亮就断言它选错了旁边口**。插接本来需要判断插头相对母口的位置，夹爪和插头的敏感性不自动等于错误。均值遮挡会引入新的边缘，故同时提供模糊遮挡，避免只凭一种填充下结论。

输出目录 `policy-occlusion-20261124` 保存原图/叠图、完整敏感性数组和每帧原始步号/输出动作/最大响应窗口，脚本为 `scripts/evaluate_luoshi_policy_occlusion.py`。

## 4. v5 首尾idle裁剪已执行

按用户确认：保留原始视频、回合、标注和replay pickle；只改变训练使用区间，内部停顿不删。

本次扫描303条已提交回合：144条成功且无力信号，可检查；87条有力记录（含失败/中止）全部跳过；另外57条failure、15条aborted跳过。判断含力信号采取保守规则：只要存在`force_telemetry/`或`force-telemetry-report.json`就跳过，即使报告不完整也不动。

在原先26条起点裁剪基础上，本次进一步调整16条：

- 新增去除开头479步、尾部660步，共1,139步，按实际时间戳约57.664秒。
- 10条做尾部裁剪；总计35条回合具有训练区间，累计排除3,242步。
- 首尾连续低动作持续至少3秒；保留至少1秒和20步上下文；动作阈值1e-4仅用于离线识别idle，未修改任何遥操/策略速度限制。
- 待删除段还需满足反馈稳定：关节跨度≤0.002rad、TCP位置分量跨度≤0.2mm、旋转表示分量跨度≤0.002。这些也是数据筛选条件，不是控制限幅。
- 尾部裁剪必须有当前commit对应的人工“已插入”标注覆盖原终局；保留至少20步已插入片段。没有证据的尾部保留。
- 若剪掉原成功终局，训练视图在最后保留步设置唯一终止、reward=1、mask=0，并保存原终局步号；原始y时刻与原始数据完全保留。已有更早的插入成功前缀优先，避免重复奖励。

新视图：`runs/luoshi_hil/insertion-v5/replay/training-intervals.json`，schema `luoshi-training-intervals-v2`。旧`training-ranges.json`内容不变。新代码优先读新文件；旧后台SAC进程仍读旧文件，不会因新schema报错。旧checkpoint内的冻结视图继续可复现；不会把已加载模型或内存池悄悄改成新数据。

实现：`training_ranges.py`、`idle_training_view.py`及`scripts/luoshi_trim_idle_views.py`；旧`luoshi_trim_demo_idle.py`检测到新视图会提示使用新入口。

执行清单与旧视图备份位于`idle-view-applied-20261124/`。本次回退只需把`replay/training-intervals.json`移入归档目录，让新启动的训练回退读取原`training-ranges.json`；不要删除回合、pickle或标注。将来再次裁剪前先运行不带`--execute`的审核，再核对清单。

## 5. 训练了多少epoch

项目按updates随机有放回采样，不是每轮顺序遍历整个数据集。这里只能换算**等效遍历次数＝抽样条数/当时训练池条数**；有些帧会被重复抽到，不保证每帧都出现这些次。图像增强也不算新增独立示教数据。

| 训练/检查点 | updates × 每池batch / 当时池大小 | 等效遍历次数 |
| --- | --- | ---: |
| BC5500 | 5500×64/14968 | 23.52 |
| 原BC完整10000 | 10000×64/14968 | 42.76 |
| 扩充示教BC完整10000（11-20） | 10000×64/23136 | 27.66 |
| critic20k：demo池 | 20000×8/19856 | 8.06 |
| critic20k：failure池 | 20000×8/25604 | 6.25 |
| 最新SAC联合30k：demo池 | 30000×8/19856 | 12.09 |
| 最新SAC联合30k：failure池 | 30000×8/25604 | 9.37 |
| 累计50k critic：demo池 | 50000×8/19856 | 20.15 |
| 累计50k critic：failure池 | 50000×8/25604 | 15.62 |
| BC正则额外审核接管池 | 30000×8/10419 | 23.03 |

SAC联合30k中的同批8条demo也提供BC正则监督；额外8条审核成功接管仅供BC监督，没有加入RL两池。因此上述两个RL池仍50:50，不能把BC参考batch计入critic的数据抽样次数。actor只经历30k次该轮联合更新，不是50k次；此前critic预训练20k时actor固定。

另一个仍在后台的`SAC-currentframe-20261119`截至本次检查处于`waiting_for_online`，12,802更新、204,832抽样transition。其池动态增大，不能用当前池大小直接声称固定epoch。它与本次累计50k对照模型是不同实验。

依据：各实验`training-config.json/config.json`、`data-split.json`、`data-audit.json`、`report.json`、`sampling-counts.json`与代码采样循环。上表分母来自训练时冻结数据，未使用今天裁剪后的新分母。

## 6. 验证与边界

- 两个真实checkpoint在相同全部3,365帧完成在线/目标Q与actor推理，结果有限，原episode/step写入CSV；构造动作未交给机器人。
- 实际完成BC/SAC两种policy、9帧、两种遮挡对照，已查看输出图像。
- 已核对新裁剪原始commit/pickle/提交动作证据、连续区间和唯一成功终止；旧视图文件不变，含力/失败回合不进入新裁剪。
- 回归覆盖：旧起点schema、目标参数与在线参数分离、批次尾部padding、actor-only报告、force/failure拒绝、终局投影/更早成功前缀优先、标签截取、idle上下文、dashboard只读路由及路径拒绝、SAC数据/critic数据加载。
- 相关26项检查通过，修改文件compile检查通过，三个页面API与浏览器实际显示正常；旧Learner进程仍存活。恢复旧checkpoint继续采用其冻结视图，不自动切换今天的新区间。
- 浏览器实际核验“我的指标”栏目和三张图，已重启的仅为看板服务。训练进程、采集进程、硬件参数没有重启或修改。

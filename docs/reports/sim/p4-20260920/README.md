# P4 BC 与奖励分类器：训练完成，性能门槛未通过

后续状态：本报告保留首轮失败结果；修复与新数据独立验收见 [P4 修复报告](../p4-fix-20260920/README.md)。
2026-09-20，已完成 P4 的数据补采、GPU 训练、checkpoint 恢复、独立 rollout 和分类器测试。**工程流程验证通过，但 BC 插入能力与分类器精度未达目标；本轮不得启用 learned reward。** 保留显式 oracle 奖励，未开始 P5 在线 SAC，也未连接真机。

## BC 结果

复用原 `make_bc_agent` / `BCAgent.update`，没有替换训练算法。数据来自 P3 的 42 条成功训练轨迹（4645 transitions）与 9 条验证轨迹（995 transitions），测试示范未参与选择。

| 训练阶段 | 真实累计 update | 本段 update | 验证集选择的 checkpoint | 独立 20-seed 成功率 |
| --- | ---: | ---: | ---: | ---: |
| 冒烟 | 1000 | 1000 | 800 | 1/20（5%） |
| 恢复后候选训练 | 10000 | 9000 | 9000 | 0/20（0%） |

9000-step 模型的归一化逐动作维平均 validation MSE 为 **0.00179788**（随机初始约 1.03662）。早期模型的失败为 16 过力、3 超时；候选模型为 **18 过力、2 工作空间/关节越界**。同一组独立 L1 reset seed 用于两个预先安排的工程评估，checkpoint 均仅按离线验证 MSE 选择；没有根据 rollout 重新挑模型、调参数或缩小测试集。

![BC 验证与 rollout](bc-results.png)

这证明离线动作拟合误差降低不能替代闭环成功。此次没有充分证据将失败归因于某一个网络/控制参数；后续应检查策略轨迹偏离示范后的状态覆盖、接触与姿态误差，并在 oracle 在线闭环中继续诊断。本次只交付真实 BC 基线，不宣称达到 P7 的 ≥80% 工程目标。

证据：[1000-step 报告](bc-smoke.json)、[恢复训练报告](bc-candidate.json)、[早期 rollout](bc-smoke-rollout.json)、[候选 rollout](bc-candidate-rollout.json)。完整模型与视频分别在 `runs/p4/bc-*-001/`、`runs/p4/bc-*-eval-001/`。

## 分类器数据与标签

另采 **400 个独立 episode：300 成功、100 失败，共 49,279 条 transition**，耗时约 1476 s（含压缩和导出）。六类失败各 16～17 条，20-seed 专家预检全成功，无 unexpected episode 或基础设施错误。数据位于 `runs/p4/classifier-data-001/`。

[全量审计](classifier-data-audit.json)通过，含文件哈希、时序、标签、replay 和七类物理回放。[seed 检查](dataset-independence.json)确认与 P3 的采集、预检、最终评估预留 seed 全部不重叠。实际分层切分为 **280 / 63 / 57** 个 episode（70% / 15.75% / 14.25%）；各类整数分配和余数取整造成轻微偏差，未跨 episode 分帧。见[数据摘要](classifier-data-summary.json)、[split](classifier-splits.json)。

| 集合 | episode | 正状态 | 负状态 | 使用方式 |
| --- | ---: | ---: | ---: | --- |
| train | 280 | 210 | 7836 | 每回合均匀接近帧 + 末尾 21 帧，去重；正负平衡抽样 |
| validation | 63 | 45 | 7854 | 完整轨迹所有帧；选择 checkpoint 和阈值 |
| test | 57 | 45 | 6934 | 固定模型/阈值后，一次性报告 |

成功轨迹只有成功终帧为正；前一帧若保持时间不足仍为负。没有把 next_observation 的成功贴到前一帧，也没有复制成功终帧凑独立正例。训练集满足 ≥200 独立正状态及 ≥1000 真实负状态。

## 分类器训练与测试

复用原双 RGB ResNet 分类器、Adam 1e-4、随机裁剪和 balanced sigmoid BCE。先训练 150 次 batch update，再从完整状态恢复到累计 **1000 次 update**（新增 850 次）；`num_epochs` 不是数据集遍历轮数。checkpoint 仅按 validation balanced BCE 选择，最终选择 **900-step**。

验证集不存在同时满足 precision ≥98% / recall ≥90% 的阈值，因此固定验证集最大 F1 的诊断阈值 **0.95016450**。该选择先写入 [selection](classifier-selection.json)，之后才读取测试集；未用测试结果重新调阈值。

| 集合 | Precision | Recall | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | 47.25% | 95.56% | 43 | 48 | 2 | 7806 |
| test | **46.24%** | **95.56%** | 43 | **50** | 2 | 6884 |

测试集按 episode 聚类 bootstrap（1000 次）的 95% 区间：precision **41.66%～51.95%**，recall **88.89%～100%**。不能把同一 episode 的连续图像当作独立样本。完整混淆矩阵、样本数、误报位置与恢复结果见[最终报告](classifier-final.json)。

![分类器曲线与混淆矩阵](classifier-results.png)

对测试结果进行不调参的事后诊断：**50 个误报来自 35 条最终会成功的轨迹，全部已经满足插入几何条件，但 0.2 s 保持尚未完成**，见[误报分析](false-positive-analysis.json)。这批数据中没有把浅插/孔外失败轨迹判成正例；但不能因此忽略近终态误报或把 precision 改算成成功率。

训练集 210 组成功终帧与前一负帧的对照中，像素完全相同的比例中位数约 **99.70%**。图像极其相近，且输入没有保持时长/力历史，这与观察到的误报类型一致；不是对任何单帧模型“不可能学习”的理论证明。原标签保留，未为提高指标修改成功定义。可观测性记录见[训练对照](observability.json)。

![误报样例：几何已到位，保持尚未完成](false-positives.png)

## 恢复、接口与门槛

- BC 和分类器均保存完整参数、优化器、step、模型/采样/增强 RNG（按各模型适用字段），恢复后完整状态与预测一致；原状态和恢复状态各做相同输入的克隆更新，结果一致且参数变化。两次验证克隆更新单列，不计入保存的训练步数。BC 和分类器还分别做了独立进程恢复训练。
- BC 跨进程恢复时 validation MSE 差约 4.4e-10；同进程 checkpoint 往返与下一步更新严格相等。这是浮点指标末位差异，不被写成跨进程逐位数值完全相同。
- 显式训练/验证路径、零动作保留、完整最终 checkpoint、数据/任务哈希和恢复配置校验已接入。旧的隐式目录扫描删除；P4 完整状态格式的用法见[训练说明](../../../simulation-training.md)。
- 分类器奖励模式仅在显式提供合格 checkpoint 时启用，每回合首次越阈值给一次奖励，保持原物理 `terminated/truncated/succeed`。记录预测/真值分歧；不允许视觉误报提前结束环境。
- **本模型 `learned_reward_ready=False`**。实际加载测试已确认拒绝启用且不静默 fallback，见[门槛测试](reward-gate-check.json)。后续继续 oracle 模式；若引入视觉到位标签或历史/状态输入，需要独立版本与重新评估，不在本次结果上事后改口径。

新增离线测试 **7/7**、奖励语义测试 **3/3**，契约回归 **11/11**、任务回归 **12/12**；受影响 Python compileall、`pip check`、`git diff --check` 通过。日志：[离线](offline-tests.log)、[奖励](reward-tests.log)、[契约](contract-regression.log)、[任务](task-regression.log)。

## 复现与归档

完整 CLI、参数含义和恢复方法见[仿真训练说明](../../../simulation-training.md)。本机实际产物：

- `runs/p4/bc-smoke-001/`、`bc-candidate-001/`：训练配置、指标、完整 checkpoint；选定策略为后者 `checkpoints/step_00009000`。
- `runs/p4/bc-smoke-eval-001/`、`bc-candidate-eval-001/`：独立 rollout 与前两条观测视频。
- `runs/p4/classifier-data-001/`：400 episode、seed/split/标签清单、图像及视频。
- `runs/p4/classifier-smoke-001/`、`classifier-final-001/`：训练与恢复；后者含冻结选择、validation/test 逐帧预测 NPZ 和误报分析。
- `runs/p4/source-snapshot.tar.gz`：源码、配置、依赖和固定模型资产，不含整套数据/checkpoint。[source-manifest.json](source-manifest.json)记录源码、模型、数据清单和选定 checkpoint 的哈希。

所有大文件保留在忽略的 `runs/` 中，未提交 Git。既有用户修改保留。P4 的训练/评估工作结束，性能问题作为明确结论留存，不能将其表述为 BC 已掌握插入、视觉奖励已可靠或完整 HIL-SERL 复现已经完成。

# v5联合Demo与Online视觉分类器训练

日期：2026-11-17（Asia/Singapore）。本轮只训练视觉奖励分类器，不更新BC/SAC策略、不连接机械臂、不启用实机自动奖励。

## 完成结果与结论

固定第5000步，严格p>0.85，未在test上调参：

| 测试来源 | 回合/帧 | 准确率 | 精确率 | 召回率 | 误报FP | 漏报FN |
|---|---:|---:|---:|---:|---:|---:|
| demo | 10 / 3724 | 98.5768% | 91.1960% | 100% | 53 | 0 |
| online | 6 / 4681 | 99.5300% | 92.2509% | 99.6016% | 21 | 1 |
| 全部 | 16 / 8405 | 99.1077% | 91.5235% | 99.8750% | 74 | 1 |

整体TP799、TN7531，平衡准确率99.4510%，负样本误报率0.9730%。正样本只有800/8405，必须同时看精确率/召回率，不能只看准确率。

旧demo test的帧身份和标签已逐一核对完全一致：原模型误报56帧→本轮53帧，准确率98.4962%→98.5768%，改善很小。新总准确率更高还受online测试样本构成影响，不能直接把总准确率变化全部归因于模型进步。

**尚未通过自动奖励验收，不启用SAC视觉奖励。** 15条含插入片段的测试回合全部提前首次触发（相对人工标注早1–21步，0.050–1.063秒）；其中5条online全部提前1–11步，0.050–0.557秒。1条全负online共277帧无误报，但样本仅1条，不能断言对所有失败场景可靠。模型report的passed表示训练/导出正常，不表示成功奖励已验收。

下一步建议在训练侧划分验证回合，检查接近插入时的边界标注，并对已标注的临近负样本增加采样做对照；保留本次test名单，不能依据test错误直接改标签或调阈值后继续当独立测试。若检查发现标签确需修改，应保存新版本并披露测试协议变化。本次没有自动追加调参实验。

全部75张误判PNG已与源观测逐像素核对一致，保留原始零起始step和观测时间戳。`first-trigger-original-steps.json`给出可直接对应标注页的原始步号与提前秒数；`test-sequence-metrics.json`里的first_trigger仍是有效序列内的偏移，不能直接当原始步号。

- [测试误判图片浏览页](../runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418/training/test-evaluation/index.html)
- [误判时间步CSV](../runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418/training/test-evaluation/errors.csv)
- [demo/online分项指标](../runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418/training/test-evaluation/by-source-summary.json)
- [首次触发原始步号和时间](../runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418/training/test-evaluation/first-trigger-original-steps.json)
- [完整产物检查](../runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418/artifact-checks.json)
- [5000 checkpoint](../runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418/training/checkpoints/step_00005000/)

## 数据和固定分集

全部90份标注已落盘并通过commit哈希校验，87份包含完整插入区间，3份明确声明整条未插入。用户确认完整插入区间后，其补集作为负样本；未确认的标注不允许自动取补集。原数据、y/f标签和标注均不改写。

| 来源 | 训练回合 | 测试回合 | 分集依据 |
|---|---:|---:|---|
| 专家demo | 50 | 10 | 沿用早上分类器固定50/10名单 |
| BC5500 online | 24 | 6 | 沿用sac-split.json的online_train/online_validation名单 |
| 合计 | 74 | 16 | 整回合互斥，不按帧打乱划分 |

注意：SAC清单中的online_validation在本次分类器实验中作为最终test，未参与选模。分类器demo分集沿用原50/10；不是BC/SAC的40/10/10训练分集，两类模型的用途不同。分类器训练不改SAC清单。原10条demo test是重复使用的基准集，不宣称它们是全新的盲测；6条online此前未用于分类器训练。

训练41,076帧（正3,858、负37,218），测试8,405帧（正800、负7,605）。沿用清理过的demo训练范围，原始步号不重排。仅使用选定30条5500 online，不加入6000数据。

## 训练配置

单D405/wrist_left，128×128 RGB，history=1，原固定ROI。ImageNet预训练ResNet-10分类器，初始化新的分类头，不从旧分类器或BC权重续训。与原基线一致：Adam 1e-4，batch32（正负各16），随机裁剪padding4，seed44，固定5000次更新，每500步保存checkpoint。未额外增加困难负样本权重。

无验证集，因此预先固定选择5000末步，test只在训练完成后评估，不在测试集上扫描checkpoint或调整阈值。严格p>0.85判为插入。

## 产物与运行状态

总目录：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v5/experiments/visual-classifier-demo-online-20261117-180418`。

- `input-annotations/`、`input-audit.json`：90份标注及哈希快照。
- `split.json`：固定74/16分集、commit哈希及来源。
- `prepared/dataset.json`、`training/dataset.json`：全部有效区间、图像契约、分集和帧数。
- `command.json`：精确启动参数；`job-status.json`、`training/progress.json`、`training.log`：任务状态与进度。
- `training/selected.json`、`training/checkpoints/`：末步模型及中间checkpoint。
- `training/test-evaluation/summary.json`：测试准确率、精确率、召回率、FP/FN。
- `training/test-evaluation/errors.csv`、`errors.json`：每个误判的回合、原始零起始步号、观测时间、概率及源NPZ。
- `training/test-evaluation/index.html`、`images/`：所有误判的实际128×128模型输入，保存为无损PNG。

训练已于18:04启动并完成5000次更新，进程退出码0，checkpoint恢复验证通过。误判是相对人工帧标签的分类错误，不等于整条任务failure。高帧准确率不能替代成功奖励验收；还需要检查首次触发是否早于标注插入、失败回合是否被误判成功。

## 代码与验证

新增`--split`入口及独立`luoshi_env/classifier_split.py`，检查集合覆盖全部标注、无交叉/重复、commit哈希一致、各组包含正负两类；原随机分集入口保留。`--split`不能与随机分集数量参数混用。补集负样本现在明确检查完整标注声明。

12项自动化检查通过，覆盖固定分集拒绝泄漏/缺漏/哈希变更、全负样本页面和训练准备、误判图片导出。真实90条prepare-only检查通过。训练时逐个校验所有使用的NPZ哈希。

# D3.5：训练动态与标签单变量对照

日期：2026-09-10。**实验执行完成，策略仍未通过 D3，两个版本闭环均为 0/20。** 本轮先完成只读检查，再按已归档决策执行 A/B，各 1000 次更新，总计 2000 次；未增加数据、模型容量或归一化改动。

## 实测结果

两组均对相同 commanded 目标评估，以下是全量数据结果，非对准初态加权探针结果。

| 指标 | executed 标签训练 | commanded 标签训练 |
| --- | --- | --- |
| 训练集 X/Y RMSE | 0.23134 / 0.21147 | 0.22887 / 0.20101 |
| 验证集 X/Y RMSE | 0.24215 / 0.22149 | 0.23789 / 0.21070 |
| 原条件闭环 | 0/20，全部超时 | 0/20，全部超时 |
| 更新次数 | 1000 | 1000 |

验证集 X/Y 改善约 1.76%/4.87%，episode 配对 bootstrap 支持小幅正向效果，但未达到两轴 RMSE <0.10 且改善 ≥30% 的门槛。验证 z 误差有所上升，完整六轴/分阶段结果保留。结论是**标签语义有影响，但本次改动不足以解释或解决当前拟合失败**。

固定探针 500/1000 步的 X/Y 误差变化很小，std 中位数明显下降；条件动作曲线接近水平，proprio 横向位置敏感性较弱。下一项优先核对输入尺度与冻结表征，并设计单独的 state 预处理对照，不追加另一项训练实验到本轮。

## 证据与验证

- [完整结论与限制](../runs/diagnosis-d35-20260910/conclusion.md)、[训练前决策](../runs/diagnosis-d35-20260910/experiment-decision.md)、[共同目标对比及区间](../runs/diagnosis-d35-20260910/paired-comparison.json)。
- [逐轴 checkpoint 误差图](../runs/diagnosis-d35-20260910/loss-per-axis.png)、[NLL/std 图](../runs/diagnosis-d35-20260910/nll-and-std-per-axis.png)、[XY 条件曲线](../runs/diagnosis-d35-20260910/xy-error-vs-action.png)、[标签实验曲线](../runs/diagnosis-d35-20260910/label-ablation-per-axis.png)。
- [输入敏感性](../runs/diagnosis-d35-20260910/input-sensitivity.json)、[探针列表](../runs/diagnosis-d35-20260910/probe-manifest.json)、[标签与初始化哈希](../runs/diagnosis-d35-20260910/ablation-manifest.json)。
- [wall-clock](../runs/diagnosis-d35-20260910/wall-clock.jsonl)、[4 项测试日志](../runs/diagnosis-d35-20260910/unit.log)、[媒体/标签/采样校验](../runs/diagnosis-d35-20260910/artifact-validation.json)。

A 先在 1e-4 的探针误差容差内复现旧 checkpoint，并重现 0/20 后才启动 B；1000 对非标签 batch 哈希及训练 RNG 全部一致。两组 checkpoint 读回的全部 state 叶节点一致。40 段视频共 6440 帧逐帧解码通过，六张图已保存。

只读阶段 30.26 秒，标签对照阶段 174.51 秒，包含初始化和评估，不是纯训练吞吐。全量证据在 `docs/reports/stage3/runs/diagnosis-d35-20260910/`，被 Git 忽略；此报告目录仅 README 与 `files.sha256`。原归档不变，本轮未 commit/push。

最终归档为 242 个文件、492,613,717 字节，约 470 MiB；完整 SHA-256 清单通过校验。`nobody` 账户读取并校验当时的 241 个产物通过，生成的 [readability.log](../runs/diagnosis-d35-20260910/readability.log) 随后加入清单。原 D0～D3 清单重新校验通过。所有实验进程已退出。

## 复现

在仓库根目录使用现有 hilserl 环境。以下新名称目录必须尚不存在；原 checkpoint 和示范数据须在本机，单独 clone Git 不包含这些大体积文件。

```bash
/opt/conda/envs/hilserl/bin/python -B scripts/stage3_d35.py inspect --name diagnosis-d35-replay
```

检查只读报告后，复用本次冻结的标签实验决策，再运行 compare。脚本先检验 A 的基线复现，失败会中止 B。

```bash
cp docs/reports/stage3/runs/diagnosis-d35-20260910/experiment-decision.json docs/reports/stage3/runs/diagnosis-d35-replay/experiment-decision.json
/opt/conda/envs/hilserl/bin/python -B scripts/stage3_d35.py compare --name diagnosis-d35-replay
sha256sum -c docs/reports/stage3/diagnosis-d35-20260910/files.sha256
```

compare 的退出码表示执行是否完整；是否达到拟合/标签影响门槛须读取 `paired-comparison.json` 及各组 `open-loop-*.json`。执行时计划快照为 [plan-at-start.md](../runs/diagnosis-d35-20260910/plan-at-start.md)，对应 manifest 中的计划哈希；当前计划后续修订不改写该快照。

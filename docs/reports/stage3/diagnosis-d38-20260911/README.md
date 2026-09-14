# D3.8：30000 步训练 + 每 5000 步 checkpoint 完整评估

日期：2026-09-11。**里程碑：step-30000 checkpoint 达到 18/20 闭环成功**（相对 D3.7 的 6/20）。同时观测到反直觉现象——**验证 RMSE 越差，闭环越好**：val_Y 在 step-5000 最低（0.140）却 0/20 闭环，在 step-30000 最高（0.204）却 18/20 闭环。

## 单变量设计

- 相对 D3.7 **唯一改动**：`UPDATE_STEPS 10000 → 30000`，加入 5k / 10k / 15k / 20k / 25k / 30k **六个 checkpoint 的完整评估**（train/val open-loop + 输入敏感性 + 20 seed 闭环）。
- 其它保持一致：网络、优化器、batch=16、seed 全部固定、示范数据、state z-score 归一化、评估 seed 10000..10019。
- 每 500 步 progress log 检查 U 型是否重复。

## 完整对照表

| step | train_X | train_Y | val_X | val_Y | sens_x | sens_y | sens_z←x | sens_z←y | **闭环** |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5000 | 0.1425 | 0.1407 | **0.1453** | **0.1402** | 35.4 | 32.1 | 11.6 | 11.2 | **0/20** |
| 10000 | 0.1758 | 0.1737 | 0.1816 | 0.1775 | 40.6 | 36.0 | 15.9 | 8.0 | 6/20 |
| 15000 | 0.1809 | 0.1789 | 0.1873 | 0.1829 | 49.9 | 42.8 | 23.8 | 7.1 | 0/20 |
| 20000 | 0.1956 | 0.1887 | 0.2031 | 0.1931 | 43.9 | 41.3 | 17.8 | 9.0 | 6/20 |
| 25000 | 0.2038 | 0.1979 | 0.2115 | 0.2031 | 46.7 | 43.2 | 14.6 | 15.8 | 6/20 |
| **30000** | 0.2047 | 0.1987 | 0.2131 | 0.2040 | 46.9 | 43.4 | 31.3 | 14.6 | **18/20** |

- best closed-loop @ step-30000（18/20）
- best val_Y RMSE @ step-5000（0.140），但闭环为 0/20
- D3.7 step-10000 checkpoint 复现完全一致（6/20，val=0.182/0.178）——**实验可复现**

## 30000 步 checkpoint 闭环细节

**18 个成功**：seeds 10000-10016（除 10017）以及 10019，插入深度全部 32-33mm（成功阈值 32mm），90-156 步完成，峰值力 0.00N。

**2 个失败**：
- seed 10017：time_limit，最终 tcp_z=80mm（远高于 socket_top=50mm），策略最后阶段抬起。
- seed 10018：time_limit，depth=+16mm（tcp_z=34mm，距 success 阈值差 16mm），最接近成功但没进去。

**所有 20 个 rollout 峰值力 0N**——策略走的是"空中对准 → 垂直下降"路径，未利用力反馈。这与训练 demo 里 force/torque 6 维恒 0 一致。

## 训练动态：U 型确认，且更长

Progress log（每 2500 步）：

```
step      val_X    val_Y
   1     0.4319   0.9124
2500     0.1649   0.1449
5000     0.1672   0.1434   ← 最优 val_Y
7500     0.1895   0.1638
10000    0.2077   0.1846
15000    0.2115   0.1924
20000    0.2249   0.2036
25000    0.2350   0.2135
30000    0.2351   0.2153   ← RMSE 单调恶化
```

- val_Y 从 5000 步的 0.143 单调升到 30000 步的 0.215（涨 50%）。
- train/val 同步变差，无过拟合迹象。
- 与 D3.7 的曲线形状完全一致——**seed 固定下训练动态是确定性的**。

## 关键发现：**监督 RMSE 与闭环成功脱钩**

D3.8 最重要的科学观察：

| checkpoint | val_Y RMSE | closed-loop |
| --- | --- | --- |
| step-5000（RMSE 最低） | 0.140 | 0/20 |
| step-15000（中段） | 0.183 | 0/20 |
| step-30000（RMSE 最高） | 0.204 | **18/20** |

**RMSE 与闭环成功负相关**。这颠覆了此前 D3-D3.7 一直假设的"RMSE 门槛"作为拟合验收标准的做法——**门槛无效**。

合理机制解释（未经进一步实验证实）：
1. **早期训练（≤10k 步）**：策略输出接近训练动作分布均值，因动作幅度小、RMSE 低；但闭环里策略"温和"、行动犹豫，遇到 covariate shift 后不断磨蹭到 time_limit。
2. **后期训练（30k 步）**：策略输出**幅度增大**、更贴近 clip 边界，逐 step 的 argmax 预测和目标偏差变大（RMSE 升高），但**闭环行动更果断**，能穿越训练分布外的状态。
3. **过程验证**：sens_x/sens_y 从 35→47 上升 33%，说明策略对输入更"敏感"（更强反应）；同时 sens_z←x 从 11→31 也上升，Z 动作对 XY 输入的串扰**加剧了**——但这次串扰**帮助**了成功（策略学到"当我 XY 偏了，先抬起来对准，再下降"的策略）。

这个"串扰有害转向串扰有益"的转变很微妙，需要 rollout 视频或轨迹重放才能确认。当前证据只是关联，不是因果。

## 判断

- ✅ **18/20 是重大进展**：从 D3.7 的 6/20 提升 3×；已经可以作为**仿真下的 BC 基线**。
- ✅ **实验可复现**：D3.7 的 step-10000 结果在 D3.8 完全一致（6/20）。
- ⚠️ **RMSE 门槛失效**：训练里最好的 RMSE checkpoint 反而闭环最差。之后不再把 RMSE 当验收判据。
- ⚠️ **成功走的路径未使用力反馈**：所有 rollout 峰值力 0N。这是 sim 的特性（专家 controller 不用力），不能迁移到真实场景。
- ⚠️ **依赖单一 seed**：18/20 的方差没有量化；多 seed 平均可能落在 15-20 之间。

## 下一步建议（不在本轮执行）

**阶段三验收**：单一 seed 达到 18/20 已足以宣告"仿真 BC 基线通过"。建议至少做：

1. **多 seed 复核**（关键）：把 AGENT_SEED、DATA_SEED、VAL_SEED 各变 3-5 组重训 30k 步，评 20 seed 闭环。若结果集中在 15-20/20，则基线稳定；若方差 >±5，说明策略成功依赖具体初始化。
2. **锁定测试集**：现有 20 seed（10000-10019）在诊断中被反复观察，应转为开发集；再另取 20 seed（比如 20000-20019）作为**独立测试集**，用 step-30000 checkpoint 无诊断地评一次，报告最终成功率。
3. **训练动态深挖**（可选）：为什么 U 型？LR schedule？Adam 二阶矩累计？看能否用 optimizer 调整让 RMSE 曲线单调下降的同时保持 18/20 闭环成功。

**跳过**：不再做 D3.9（剔除恒零维度）——目前 18/20 已经证明主要瓶颈解决；进一步的输入表示改动应在多 seed 稳定性验证后再做。

## 证据入口

- [manifest.json](../runs/diagnosis-d38-20260911T073918Z/manifest.json)：起始时间、参数、假设、与 D3.7 的父子关系。
- [source-hashes.json](../runs/diagnosis-d38-20260911T073918Z/source-hashes.json)：12 个源码 SHA-256。
- [state-stats.json](../runs/diagnosis-d38-20260911T073918Z/state-stats.json) / [.npz](../runs/diagnosis-d38-20260911T073918Z/state-stats.npz)：训练集 state 统计（与 D3.6/D3.7 一致）。
- [summary.json](../runs/diagnosis-d38-20260911T073918Z/summary.json)：完整对照表、6 个 checkpoint 的评估、61 个 progress 点、最佳 checkpoint 判定。
- [eval-step-XXXXX.json](../runs/diagnosis-d38-20260911T073918Z/eval-step-30000.json)：每个 checkpoint 的详细数据（可单独引用）。
- [checkpoints/step-XXXXX/](../runs/diagnosis-d38-20260911T073918Z/checkpoints/step-30000/)：flax 格式 checkpoint 权重，可 restore 复现闭环。
- [wall-clock.jsonl](../runs/diagnosis-d38-20260911T073918Z/wall-clock.jsonl)：训练+评估时序日志。
- [files.sha256](files.sha256)：82 项产物 SHA-256，跨账户 (`nobody`) 读取通过。

## 复现

```bash
/opt/conda/envs/hilserl/bin/python -B scripts/stage3_d38.py
sha256sum -c docs/reports/stage3/diagnosis-d38-20260911/files.sha256
```

复用 `docs/reports/stage3/runs/review-lclebayy/` 的 360 段 MuJoCo 示范。归档 `docs/reports/stage3/runs/diagnosis-d38-20260911T073918Z/`（375 MiB，含 6 组 checkpoint 权重；`.gitignore` 排除）；本报告目录仅保留 README + SHA-256 清单。GPU 训练 ~180 秒，6 个 checkpoint 评估约 36 min，总耗时 ~40 min。

## 限制

- 单 seed，方差未量化。
- 20 个评估 seed 从 D0 起被反复观察，已成开发集；泛化验收需要独立测试集。
- 全部成功 rollout 峰值力 0N；策略未学到力反馈路径，不适合迁移到真实场景。
- U 型训练动态与 RMSE/闭环脱钩现象仅在 sim 环境下、这份数据集上观测到，未验证是否在其它任务或架构下同样出现。
- 未 commit/push。

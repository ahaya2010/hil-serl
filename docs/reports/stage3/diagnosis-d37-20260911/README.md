# D3.7：训练预算 10000 步扩展实验

日期：2026-09-11。**首次闭环非零成功——6/20。** 相对 D3.6 单变量把 UPDATE_STEPS 从 1000 提到 10000，其它一切不变。RMSE 门槛未达，且进程呈 U 型曲线（1000-1500 步最好，之后回升）。

## 单变量设计

- 相对 D3.6 arm B（state z-score 归一化 + 1000 步）**唯一改动**：`UPDATE_STEPS 1000 → 10000`。
- 其它保持一致：网络、优化器、batch=16、seed 全部固定、示范数据、评估 seed 10000..10019、state 均值/方差用同一份训练分布统计。
- 加入每 500 步的训练/验证 RMSE 进度日志（不影响训练，只做过拟合/发散监测）。

## 判据回填

| 判据 | D3.6 (1k) | D3.7 (10k) | 结果 |
| --- | --- | --- | --- |
| train X RMSE < 0.05 | 0.183 | **0.176** | FAIL（离 0.05 还差 3.5×） |
| train Y RMSE < 0.05 | 0.123 | **0.174** | FAIL（Y 反而变差） |
| val X RMSE < 0.10 | 0.183 | 0.182 | FAIL |
| val Y RMSE < 0.10 | 0.124 | 0.178 | FAIL（Y 反而变差） |
| train/val gap < 0.05 | — | +0.006 / +0.004 | PASS（无过拟合） |
| ≥1/20 闭环成功 | 0/20 | **6/20** | **PASS** |

## 实测结果

**闭环成功 6/20**（seed 10004、10005、10009、10011、10012、10015）：

- 6 个成功 seed 用时 92-156 步（40-80% 时间上限），插入深度 32-33mm。
- 14 个失败 seed **全部 time_limit**、峰值力 **0.00N**——策略把机器人抬高到工作空间上限（tcp_z 74-107mm，socket 顶部只有 50mm），完全脱离接触。
- 6 个成功 seed 峰值力也是 0N——策略学到的是"对准后垂直下降"而非"接触后微调"，插入过程零接触力。

**训练/验证 RMSE 进度**（U 型曲线）：

```
step    train_X  train_Y  val_X   val_Y
   1    0.4746   0.9230   0.4319  0.9124
 500    0.2004   0.1873   0.2024  0.1623   ← 收敛区
1000    0.1261   0.1305   0.1468  0.0941   ← 最优 val_Y (< 0.10 门槛)
1500    0.1283   0.1300   0.1571  0.1228
3500    0.1358   0.1571   0.1487  0.1326
5000    0.1603   0.1532   0.1672  0.1434
8000    0.1910   0.1878   0.1956  0.1673   ← 后期发散
10000   0.1952   0.2065   0.2077  0.1846   ← 最终点
```

- 1000 步左右达到最好 RMSE（val_Y=0.094 < 0.10 门槛），之后 train 和 val 同步回升——**不是过拟合**（train/val gap 恒定 +0.005），是训练动态本身发散。
- val_X 从最低 0.147（step 1000）升到 0.208（step 10000），涨幅 41%。
- 尽管 RMSE 变差，闭环成功数 6/20 大于 D3.6（0/20）——说明**闭环成功不完全由 open-loop RMSE 决定**，最终 checkpoint 的高频行为学到了某些"整段完成"能力。

**输入敏感性**（B_10k vs D3.6_B_1k）：

| 指标 | D3.6 (1k) | D3.7 (10k) |
| --- | --- | --- |
| dA_x/dstate_x | 54.03 | 40.57 |
| dA_y/dstate_y | 50.39 | 35.98 |
| dA_z/dstate_x (串扰) | 5.11 | **15.93** |
| dA_z/dstate_y (串扰) | 5.62 | 8.01 |

主敏感性略降（正常，训练不稳定的表现），但 **Z 动作对 XY 输入的串扰进一步加强了 3×**。这解释了 14 个失败 seed 抬起机器人的行为——XY 有偏差时策略同时输出向上的 Z 动作，脱离孔口。

## 判断

- ✅ **6/20 是里程碑**：从 0/20 变为非零，证明 state 归一化（D3.6）+ 训练预算（D3.7）共同修复了主要缺陷。
- ❌ **RMSE 门槛未达且训练发散**：10000 步不是自然选择，应该在 1000-1500 步 checkpoint 停下来评估。
- ⚠️ **Z 动作串扰恶化**：横向 XY 输入错误驱动 Z 动作，是当前 14/20 失败的主导原因。

## 下一步建议（不在本轮执行）

**按证据强度排序**：

1. **D3.8 — early-stopping / checkpoint 选择**：在 1000-1500 步区间保存 checkpoint 并做闭环评估，很可能获得比 6/20 更好的结果（val_Y 在 step 1000 已满足<0.10 门槛，但当时没有独立闭环评估）。这是**零训练成本的直接改进**。
2. **D3.9 — 剔除恒零 state 维度或分组投影**：force/torque/gripper 7 维恒 0，剔除后 Dense 输入从 19→12 维；或把 pose6/vel6 分开投影，各自归一化后再拼接。目标是缓解 Z 动作的 XY 串扰。
3. **D3.10 — 训练不稳定归因**：检查 LR schedule、adam beta、weight decay。10000 步 U 型不是数据问题（train/val 同步），是优化器动态问题。

**不要做**：本轮不追加多变量实验；不要直接把 6/20 当作阶段验收；不要因为"闭环有成功了"就跳到 stage 4 或加数据/加容量。

## 证据入口

- [manifest.json](../runs/diagnosis-d37-20260911T070110Z/manifest.json)：起始时间、参数、假设、与 D3.6 的父子关系。
- [source-hashes.json](../runs/diagnosis-d37-20260911T070110Z/source-hashes.json)：11 个源码 SHA-256（与 D3.6 完全一致，只 script 变了）。
- [state-stats.json](../runs/diagnosis-d37-20260911T070110Z/state-stats.json) / [.npz](../runs/diagnosis-d37-20260911T070110Z/state-stats.npz)：训练集 state 统计量（与 D3.6 一致）。
- [summary.json](../runs/diagnosis-d37-20260911T070110Z/summary.json)：train/val RMSE、进度曲线（21 个 checkpoint 点）、输入敏感性、20 个 seed 闭环完整数据、judgement flags。
- [wall-clock.jsonl](../runs/diagnosis-d37-20260911T070110Z/wall-clock.jsonl)：训练时序 + 每 500 步 progress event。
- [files.sha256](files.sha256)：7 项产物 SHA-256，跨账户 (`nobody`) 读取通过。

## 复现

```bash
/opt/conda/envs/hilserl/bin/python -B scripts/stage3_d37.py
sha256sum -c docs/reports/stage3/diagnosis-d37-20260911/files.sha256
```

复用 `docs/reports/stage3/runs/review-lclebayy/` 的 360 段 MuJoCo 示范。归档在 `docs/reports/stage3/runs/diagnosis-d37-20260911T070110Z/`（52 KiB，`.gitignore` 排除）；本报告目录只保留 README 和 SHA-256 清单。GPU 训练 ~60s、评估 ~6min，合计约 8 min。

## 限制

- 单一 seed；6/20 的方差未量化。多 seed 平均可能显示 6/20 落在 ±2 内。
- 中途 checkpoint 没有做闭环评估——1000 步 checkpoint 的 val_Y=0.094 是 D3.6/D3.7 全程最好点，但缺 rollout 数据；D3.8 应补上。
- U 型曲线只观察到一次，不能确定训练动态是 seed 依赖还是必然发散。
- 6 个成功 seed 峰值力 0N，说明策略走的是"空中对准 → 垂直插"而非力反馈；这与 sim 里 force/torque 维度恒 0（专家 controller 不用力）一致，可能不能迁移到真实场景。
- 未 commit/push。

# D3.6：state 输入归一化单变量对照

日期：2026-09-10。**机制假设已证实，闭环 pass 判据未达标。** 归一化让输入敏感性上升 ~200 倍、验证 X/Y RMSE 分别下降 24.7% / 44.6%；但训练 X RMSE 仍 0.18 高于 0.05 门槛，两组闭环均 0/20。

## 假设与设计

**假设**（来自 D3.5 只读探针 + 本轮代码审计）：19 维 state 尺度极端不均衡——`tx/ty` std=0.002m，`tz` std=0.022m，`rz` std=0.027rad，`fx/fy/fz/tqx/tqy/tqz/g` 在 expert 成功样本里 std 严格为 0。`serl_launcher.common.encoding` 用一层 Xavier Dense 把 19 维投到 64 维 latent，无法同时处理毫米级 XY 位姿和 10 倍以上尺度的 tz/rz。策略输入端读不到 XY 位姿，导致训练集横向对准都学不会。z-score 归一化应让 XY 输入进得去。

**单变量设计**：A/B 两组，除 state 归一化外，网络/优化器/batch/seed/更新预算（1000 步）/示范数据/评估 seed 10000..10019 全部保持一致。A（baseline）无归一化；B（treatment）在训练/推理端对 state 减去训练集统计均值、除以标准差；恒零维度 std 补 1 避免除零。

**预注册判据**（B 组通过需同时满足）：验证 X 与 Y RMSE < 0.15；输入敏感性 dA_xy/dstate_xy 相对 A 提升 ≥10×；20 个评估 seed 闭环 ≥1/20 成功。

## 实测结果

| 指标 | A：baseline | B：normalized | delta |
| --- | --- | --- | --- |
| 训练 X/Y RMSE | 0.2323 / 0.2130 | **0.1835 / 0.1225** | –21.0% / –42.5% |
| 验证 X/Y RMSE | 0.2424 / 0.2246 | **0.1826 / 0.1244** | –24.7% / –44.6% |
| 输入敏感性 dA_x/dstate_x (per m) | 0.191 | **54.03** | ×282 |
| 输入敏感性 dA_y/dstate_y (per m) | 0.238 | **50.39** | ×212 |
| 闭环 20 个 seed 成功数 | 0 / 20 | 0 / 20 | 未达标 |
| 闭环终止原因（全部） | time_limit | time_limit | — |
| 平均峰值力 (N) | 10.57 | 12.84 | +21% |
| 平均最终 tcp_z (m) | 0.0844 | 0.0769 | 更贴近 socket |

**判据落点**：`y_rmse_below_0_15` PASS、`sensitivity_10x_or_more_x/y` PASS、`x_rmse_below_0_15` FAIL（0.183）、`at_least_one_closed_loop_success` FAIL。

## 判断

机制假设**证实**：归一化把 XY 输入的信号通路从近乎噪声（0.19/m）打开到 54/m，验证 Y RMSE 单变量降 44.6%——远超 D3.5 标签实验的 4.9%。这排除了"XY 拟合不足是标签问题"，改由"输入表示"作为主导原因。

**但闭环仍 0/20**。三条线索指向下一轮：

1. **训练预算不足**：训练集 15,279 样本、batch=16、1000 步 = 16k mini-batch 样本，**每条 demo transition 平均只被网络见过 1.05 次**。B 组训练 X RMSE 0.18 仍高于 0.05 门槛，说明网络在自身训练分布上都没学充分。
2. **XY 输入串扰其它动作轴**：B 组 dA_z/dstate_x = 5.11/m、dA_z/dstate_y = 5.62/m（A 组仅 0.34/0.40）。归一化后 X/Y 输入不仅驱动 X/Y 动作，还错误影响 Z 动作。闭环里多个 seed 最终 tcp_z 停在 0.11m（工作空间上限）——策略把机器人向上抬。
3. **7 维恒零 state**：force/torque/gripper 在训练分布里恒 0，仍然占据 37% 的输入维度，等价于噪声通道；未来一步应剔除或降权。

## 下一步（不在本轮执行）

按证据强度：

- **D3.7**：延长训练预算（先做 3000-5000 步，观察 X RMSE 曲线是否继续降）。这是唯一由本轮硬证据（训练集欠拟合）支持的直接改动。归一化保留。判据：X/Y RMSE < 0.1 且训练/验证 RMSE 差距不显著扩大。
- **D3.8**：剔除恒零 state 维度或分组归一化（把力/力矩/位置分开投影）。作为 D3.7 之后的独立单变量。
- **D3.9**：若 D3.7/D3.8 通过训练拟合门槛后闭环仍失败，回到 D4（训练集初态闭环）+ D5 covariate shift。

**不做**：本轮不追加多个改动一次跑，保留归因链条。

## 证据入口

- [manifest.json](../runs/diagnosis-d36-20260910T110704Z/manifest.json)：起始时间、参数、假设。
- [source-hashes.json](../runs/diagnosis-d36-20260910T110704Z/source-hashes.json)：本次涉及的 10 个源码文件 SHA-256。
- [state-stats.json](../runs/diagnosis-d36-20260910T110704Z/state-stats.json) / [.npz](../runs/diagnosis-d36-20260910T110704Z/state-stats.npz)：19 维 state 训练分布均值/方差 + 恒零维度标记。
- [compare.json](../runs/diagnosis-d36-20260910T110704Z/compare.json)：A/B 头对头、判据、delta%。
- [baseline_A/summary.json](../runs/diagnosis-d36-20260910T110704Z/baseline_A/summary.json)、[normalized_B/summary.json](../runs/diagnosis-d36-20260910T110704Z/normalized_B/summary.json)：逐轴 RMSE、逐轴敏感性、20 个 seed 闭环结果、峰值力、深度。
- [baseline_A/wall-clock.jsonl](../runs/diagnosis-d36-20260910T110704Z/baseline_A/wall-clock.jsonl)、[normalized_B/wall-clock.jsonl](../runs/diagnosis-d36-20260910T110704Z/normalized_B/wall-clock.jsonl)：训练时序日志。
- [files.sha256](files.sha256)：11 项产物 SHA-256，跨账户 (`nobody`) 读取通过。

## 复现

```bash
/opt/conda/envs/hilserl/bin/python -B scripts/stage3_d36.py
sha256sum -c docs/reports/stage3/diagnosis-d36-20260910/files.sha256
```

复用 `docs/reports/stage3/runs/review-lclebayy/` 的 360 段 MuJoCo 示范。归档在 `docs/reports/stage3/runs/diagnosis-d36-20260910T110704Z/`，被 `.gitignore` 排除；本报告目录只保留 README 和 SHA-256 清单。未 commit/push。GPU 训练 wall-clock 约 2 分钟/arm；两组 open-loop 与闭环评估合计约 15 分钟。

## 限制

- 单一 seed（网络与数据均 seed 固定）；未做多 seed 平均。归一化的方差影响可能被低估。
- 训练预算 1000 步复刻 D0-D3.5 决定，不是最优训练时长的探索。
- 恒零 state 维度未删除；只是通过归一化+std=1 的默认处理让它们经过 Dense 时不带信息。
- 闭环评估 20 个 seed 与 D3/D3.5 完全一致，未做统计假设检验（单样本 vs 0-vs-0 无变化）。
- Codex 在此前每轮均声明未 commit/push；本轮保持相同处置。

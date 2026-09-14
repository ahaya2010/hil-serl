# D3 根因复核与仿真执行方案

日期：2026-09-14。目标是先在当前 MuJoCo 无头环境中稳定跑通插入任务，再决定是否为无 guard 的策略重新训练。

## 结论

原始 0/20 不是数据量不足或标签延迟单独造成的。最有证据的主因是 `state` 未归一化：XY 位姿的标准差约 0.002 m，和 `tz/rz` 等大约 10 倍更大的量一起经过一层 Dense，毫米级横向误差的信号被压弱。D3.6 的 z-score 单变量实验把 `dA_x/dstate_x` 从 0.191 提升到 54.03、`dA_y/dstate_y` 从 0.238 提升到 50.39，验证集 XY RMSE 分别下降 24.7% 和 44.6%。这证明了输入表示问题是原 0/20 的主要原因。

归一化后 1000 步仍为 0/20，说明还存在训练预算和闭环行为问题。D3.7 的 10000 步得到 6/20，D3.8 的 30000 步得到 18/20；同一轮的验证 RMSE 最好点（5000 步）反而是 0/20，因此 RMSE 不能作为闭环 checkpoint 选择指标。长训策略的横向输入对 Z 输出产生明显串扰：D3.8 的 `dA_z/dstate_x` 和 `dA_z/dstate_y` 为 31.28 和 14.59。两个失败 seed 的症状分别是抬升后超时、下降不够深。

最后的受约束对照验证了可执行修复：读取同一 D3.8 step-30000 权重，在每步只执行 `a_z = min(a_z, 0)`，raw 基线在 OSMesa 下为 18/20，guard 后为 **20/20**。guard 改动了 804 个正 Z 命令；所有 rollout 深度达到约 32 mm，未改变物理参数、网络权重、评估 seed 或 action queue。随后在未参与 checkpoint 选择的 20000--20019 seed 上复测，raw 为 17/20，guard 仍为 **20/20**。

## 假设处置

| 假设 | 证据 | 结论 |
| --- | --- | --- |
| executed/commanded 标签语义 | D3.5 A/B 的 XY RMSE 仅改善 1.76%/4.87%，两组均 0/20 | 不是当前主因，暂缓 |
| action delay | 零延迟仍 0/20；guard 在原有 0～2 步 delay 下 20/20 | 不是当前仿真主因，保留后续真机核对 |
| 未归一化 state | D3.6 敏感性提升约 200 倍，RMSE 显著下降 | 已确认主因 |
| 训练步数/闭环行为 | 1k/10k/30k 为 0/20、6/20、18/20；cross-axis Z 串扰随 checkpoint 改变 | 已确认次主因 |
| 恒零 force/torque/gripper 维度 | 训练成功样本恒零，但尚未做独立消融 | 非阻塞，暂不改输入结构 |

## 立即执行方案

1. **冻结仿真基线**：固定训练集统计量、D3.8 step-30000 checkpoint、`argmax=True`、action queue、随机化范围和 seed 10000--10019。闭环成功数是主指标，open-loop RMSE 只作诊断。
2. **使用 guard 作为仿真安全适配层**：在 actor 输出和 `env.step` 之间记录 `raw_action`，再执行 `np.clip` 后的 `a_z = min(a_z, 0)`。不把 guard 写进物理环境，也不把修改后的 action 回写训练标签，避免掩盖策略问题。
3. **验收结果**：同一 20 seed 已连续重跑 3 次，raw 均为 18/20，guard 均为 20/20；未观察过的 20000--20019 seed 上，raw 为 17/20，guard 为 20/20。结果已归档逐步 action、最终深度、最高 Z、终止原因、峰值力和 `files.sha256`。
4. **处理渲染稳定性**：服务器 EGL 在约 50 步像素回读处会 abort；复现脚本默认使用 OSMesa。部署文档应记录 `libosmesa6` 和 `MUJOCO_GL=osmesa`，避免把渲染后端崩溃误判为策略失败。

独立 seed 目前完成了一次 20 seed 运行，guard 已达到 20/20；后续仍需在环境随机化和渲染后端变化下重复，保留每次的环境、权重和 SHA-256 清单。

## 后续无 guard 方案

仿真 20/20 稳定后，再做单变量训练实验：保留 state z-score，给 Z 输出使用非正约束（或在策略 head 中将 Z 拆成“对准完成后下降”的阶段头），并把 BC 损失改为按动作轴归一化的确定性 MSE。每个 checkpoint 必须做完整闭环评估，选择标准为独立 seed 成功率，而不是 RMSE。只有无 guard 在独立测试集达到至少 19/20，才进入接触力、视觉扰动或真机迁移工作。

## 复现入口

- [D3.6 归一化报告](reports/stage3/diagnosis-d36-20260910/README.md)
- [D3.7 训练预算报告](reports/stage3/diagnosis-d37-20260911/README.md)
- [D3.8 checkpoint 扫描报告](reports/stage3/diagnosis-d38-20260911/README.md)
- [Z guard 评估脚本](../scripts/stage3_z_guard_eval.py)
- [Z guard 结果](reports/stage3/runs/diagnosis-z-guard-20260914/summary.json)
- [独立 seed 探针结果](reports/stage3/diagnosis-z-guard-20260914/holdout-summary.json)
- [3 轮重复结果](reports/stage3/runs/diagnosis-z-guard-repeat-20260914/summary.json)
- [独立 seed 归档结果](reports/stage3/runs/diagnosis-z-guard-holdout-20260914/summary.json)

正式仿真配置通过 `NUBELAX_STATE_STATS` 和 `NUBELAX_Z_GUARD=1` 启用 [NubelaX state/action wrappers](../serl_robot_infra/nubelax/wrappers.py)。两个开关默认关闭；使用 D3.8 checkpoint 的 `examples/train_bc.py` actor 必须显式设置这两个变量，保证 state normalization 与 guard 生效。

复现命令：

```bash
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa \
  /opt/conda/envs/hilserl/bin/python -B scripts/stage3_z_guard_eval.py \
  --name diagnosis-z-guard-$(date -u +%Y%m%dT%H%M%SZ)
sha256sum -c docs/reports/stage3/runs/diagnosis-z-guard-20260914/files.sha256
```

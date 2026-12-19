# 阶段 4A：物理数据与 BC

检查通过。此数据为官方 AR5 W4C4A2 候选模型、近似固定 AG-165-90 工具的 MuJoCo 渲染和积分轨迹。全部示教来源为 scripted_expert，未冒充人工数据。

| 数据 | 回合 | transitions | seed |
|---|---:|---:|---|
| train | 60 | 2890 | 1000–1059 |
| validation | 10 | 467 | 2000–2009 |
| test | 10 | 476 | 3000–3009 |

三路 128×128 RGB + 105D 状态 → 12D 动作。各回合保存 N+1 观测、N 个实际执行动作/提议动作、reward、terminated、truncated、mask、source、接触力和几何指标；split 按完整回合划分。NPZ 校验后用最后写入的 JSON commit 公开，未提交文件不参与恢复。示教数据路径：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/dataset`。

BC 使用现有 BCAgent、三路 small-CNN、训练集拟合的 105D 归一化、MSE、无裁剪/Dropout，batch 64、Adam 3e-4，共 2,000 更新。验证集选择 step 1900，不使用 rollout 测试结果选模型。

- 初始验证 MSE：0.81669149
- 最佳验证 MSE：0.00182987
- 独立纯策略 rollout（4000–4019）：19/20 成功。
- seed 4000 超时：最终横向误差 0.813 mm，未达到 0.6 mm 成功门限，保留失败视频。
- 完整 checkpoint 参数/优化器/RNG 恢复一致；恢复后下一次梯度更新完全一致。

Checkpoint：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/bc/checkpoints/step_00001900`。视频及逐回合数据：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/bc/evaluation`。

接管数据已另采 20 回合（5000–5019，2 倍初始扰动），1183 个在线 transitions，584 个纠正 transitions。`buffer/` 保存整个执行序列，`demo_buffer/` 只保存实际仿真专家接管片段，保留原 masks，dones=True 防止跨片段像素拼接。接管仍为 scripted_expert，没有真人参与。

复验命令和最终 SAC 结果见本目录 README 与阶段 4B 报告。当前只有短程预持插入任务，不代表实机可直接部署，也没有完成 AG-165-90 夹持建模或独立拔出策略训练。

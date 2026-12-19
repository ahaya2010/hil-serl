# 阶段 4B：BC → SAC → 接管采集 → 继续训练 → rollout

流程检查通过。训练与评估均使用实际 MuJoCo 物理环境、三路 RGB、105D 状态和 12D 动作。没有连接实机，没有真人参与本次接管采集。

| 纯策略模型 | 常规扰动（4000–4019） | 2 倍扰动（6000–6009） |
|---|---:|---:|
| BC step 1900 | 19/20 | 4/10 |
| SAC step 400 | 19/20 | 5/10 |
| SAC step 500，第二轮新数据 | 19/20 | 6/10 |

这是固定小样本回归评估，不是统计显著提升的证据；困难分布仍有失败。评估回合没有接管，失败与超时全部保留。BC 模型仅按验证 MSE 选出；SAC 固定更新预算，不按这些测试回合挑选最优 checkpoint。

## 数据回环

1. 从 BC 将 actor/encoder/105D scaler 转移到 12D SAC，初始动作最大差 `2.98e-08`；critic 与优化器重新初始化，探索方差单独初始化。
2. 第一轮 20 回合（5000–5019）：在线 `1183` 条、纠正 `584` 条，20/20 在接管辅助下成功。接近孔口错位或达到策略时间预算时触发 scripted_expert。
3. 按 50% 原始示教、25% 在线、25% 纠正采样，SAC 更新到 300；恢复完整 checkpoint 和采样 RNG，再更新到 400。actor 学习率 3e-6，critic 3e-4，BC anchor 权重 100。
4. 用 SAC 400 再采集 10 个新初始状态（5200–5209）：在线 `520` 条、纠正 `266` 条，辅助成功 10/10；保留 optimizer，换新 replay 再更新至 500。这是实际的第二次闭环。
5. 两轮 `buffer/` 与 `demo_buffer/` 分开保存；每对文件写完并 fsync 后才写 commit marker。恢复验证哈希、step、实际动作、前后图像、mask 和纠正索引一致，忽略未提交孤儿文件。

所有 scripted_expert 和 human 源分别编码。真人入口已实现键盘/3D 鼠标遥操、双臂接管/回中交还，但本次没有真人设备验收，因此不能称为已经采到“人工 demo”。

## 恢复与回放检查

- checkpoint 状态恢复逐位一致。
- 最终 checkpoint 在独立进程加载；对同一批 47 个归档观测逐步推理，动作最大差 0。重新渲染后的 seed 4000 仍成功，但由 47 步变为 42 步：初始物理状态完全一致，右腕图像 3 个颜色通道相差 1 灰度。闭环对微小视觉差异敏感，不保证跨进程 rollout 逐帧相同；证据见 `final-restored/checkpoint-policy-identity.json`。
- SAC 恢复后下一步检查最大差 `1.49e-08`，非逐位相等；有限值与 atol=1e-6/rtol=1e-5 检查通过，整数步数和 RNG 必须完全一致。
- 第二轮 actor 参数最大变化 `0.000351341`，critic 参数最大变化 `0.0321805`，不是空跑。
- `online-5000` 按归档执行动作重新积分，状态误差 0，视频含 policy / scripted_expert 标注。没有把策略提议动作当执行动作存储。
- 早期两次检查发现并修复了嵌套训练指标日志问题，以及 GPU 继续更新逐位比较过严的问题；原始日志保留在 runs 中。没有跳过失败的检查。

## 文件

- 最终 checkpoint：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/hil-cycle2/checkpoints/step_00000500`
- 原始示教：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/dataset`
- 第一轮 buffer：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/hil/replay`
- 第二轮 buffer：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/hil-cycle2/replay`
- 最终逐回合 rollout：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/hil-cycle2/evaluation` 与 `challenged/`
- [真实场景截图](../../../../runs/luoshi_mujoco/20261024/scene.png)
- [SAC 成功 rollout 视频](../../../../runs/luoshi_mujoco/20261024/sac-rollout.mp4)
- [接管纠正视频](../../../../runs/luoshi_mujoco/20261024/hil-takeover.mp4)
- [BC 失败视频（seed 4000）](../../../../runs/luoshi_mujoco/20261024/bc/evaluation/rollout-4000.mp4)
- [训练与成功率图](../../../../runs/luoshi_mujoco/20261024/training-results.png)
- [接管轨迹图](../../../../runs/luoshi_mujoco/20261024/takeover-trace.png)

模型 W4C4A2 与现场 W4C1C5 尚待核对；AG-165-90 的尺寸/质量/惯量/指尖/夹持摩擦尚待真实 CAD 标定。当前是固定预持工具、短程插入任务；没有宣称视觉领域迁移、实机 rollout、实机自动分类器、抓取或独立拔出策略已验收。

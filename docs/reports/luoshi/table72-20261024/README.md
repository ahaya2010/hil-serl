# 72 cm 桌面母口：数据、接管与训练交付

> 历史冻结说明：本页对应旧夹爪/旧相机版本，复现使用 commit `f5a80f1`。当前 AG-160-95-W-S CAD、D405/ZED Mini 和扩大训练见 [2026-10-25 报告](../cad-cameras-20261025/README.md)。旧产物保留，不与新域混用。

2026-10-24 完成。位置：`runs/luoshi_mujoco/table72-20261024/`（约 4.1 GB，不进入 Git）。[返回总目录](../../../luoshi-work-index.md)。

任务为中央立柱双臂安装、左臂预持公头、母口朝上固定于桌面、右臂停放。用户尺寸：双臂安装高 **1.3 m**、基座原点间距 **8 cm**、桌面上表面 **0.72 m**。母口夹具暂定高 30 mm，因此孔口在 0.75 m；夹具高度、法兰旋转、AG 指尖和 TCP 仍需现场标定。

| 阶段 | 实测结果 | 检查与证据 |
|---|---|---|
| 物理与场景 | 桌面 0.72 m；右臂命令屏蔽后关节漂移 0；专家 20/20 | [01-physics.md](01-physics.md)，含碰壁反例、超时、三路 RGB |
| 示教 | 80 条，60/10/10 回合划分；共 3,746 步 | [数据与训练](02-data-training.md)，逐回合哈希和身份检查 |
| BC | 2,000 次更新；验证最优 step 1600；自主 20/20、两倍偏差 10/10 | 验证 MSE 0.686918 → 0.00103839；checkpoint 与下一步更新恢复通过 |
| 仿真接管采集 | 20 回合、1,144 步；15 回合接管、304 纠正步；辅助完成 20/20 | online/correction 分开提交；来源为 **scripted_expert，真人 0** |
| SAC | BC 初始化后更新 400 次；自主 20/20、两倍偏差 10/10 | actor/critic 均变化；完整状态恢复通过；新进程另测 5/5 |
| 展示回放 | BC、自主 SAC、接管各一段 | 归档执行动作重新积分，三段最大状态误差均为 0 |

BC 与 SAC 在本次小样本评估上持平，不能声称纠正训练提高了成功率。当前已验证的是**脚本纠正参与的仿真训练回环**，没有完成真人接管采集或实机 HIL 验收；视觉/接触与实物仍存在差异。此版本使用几何自动终局和势函数奖励，不是已经接入实机成功分类器的稀疏奖励实验。

## 直接查看

- [SAC 自主插入视频](../../../../runs/luoshi_mujoco/table72-20261024/videos/sac-autonomous-4000.mp4) · [结果截图](../../../../runs/luoshi_mujoco/table72-20261024/videos/sac-autonomous-4000.png)
- [策略 → 脚本接管视频](../../../../runs/luoshi_mujoco/table72-20261024/videos/scripted-takeover-5000.mp4) · [接管轨迹图](../../../../runs/luoshi_mujoco/table72-20261024/takeover-trace.png)
- [BC 自主插入视频](../../../../runs/luoshi_mujoco/table72-20261024/videos/bc-autonomous-4000.mp4)
- [训练曲线和成功率对比](../../../../runs/luoshi_mujoco/table72-20261024/training-results.png)
- [独立进程恢复后的 rollout](../../../../runs/luoshi_mujoco/table72-20261024/restored-evaluation/rollout-7000.mp4)

## 保留位置

以下路径均相对本次实验根目录 `runs/luoshi_mujoco/table72-20261024/`。

| 产物 | 目录/文件 |
|---|---|
| 80 条专家示教、split 与提交记录 | `dataset/demonstrations/`、`dataset/commits/`、`dataset/manifest.json` |
| 最优 BC checkpoint | `bc/checkpoints/step_00001600/` |
| 最终 SAC checkpoint | `hil-final/checkpoints/step_00000400/` |
| 全部策略采集轨迹 | `hil-final/replay/buffer/` |
| 纠正步骤与对应前后观测 | `hil-final/replay/demo_buffer/` |
| 成对提交与来源标记 | `hil-final/replay/commits/`、`hil-final/interventions.json` |
| BC/SAC 逐回合评估 | `bc/evaluation/`、`bc-challenged/`、`hil-final/evaluation/`、`hil-final/challenged/` |
| 独立恢复检查 | `restored-evaluation/report.json` |
| 指标、参数变化和恢复检查 | `bc/report.json`、`hil-final/report.json` |
| 24 个 checkpoint 的路径、大小、SHA-256 | [artifact-index.json](../../../../runs/luoshi_mujoco/table72-20261024/artifact-index.json) |
| 三倍偏差失败尝试（保留，未参与最终训练） | `hil/replay/`、`hil.log` |
| 检查日志、视频与图片 | `physics.log`、`regression.log`、`videos/`、`training-results.png` |

基础示教与纠正 buffer 都已保留。所有 BC 每 100 步的 20 份 checkpoint、SAC 每 100 步的 4 份 checkpoint 均保留，含网络、优化器、步数、PRNG、采样状态与元数据。未把数据域不同的历史模型覆盖或混入本次结果。

## 下一步

1. 明天优先验 AG-165-90、安装方向/TCP、鼠标方向与停止/接管，再采真实数据；[实机前离线验收](../preflight-20261024/README.md)已准备配置草稿与数据契约证据。
2. 有真人操作员时执行 [仿真遥操/接管命令](03-reproduce.md)，单独保存 `human` 数据，再进行一轮训练；本次自动纠正数据不能改名为真人数据。
3. 以实测夹具、安装旋转、指尖、TCP 更新模型后，重做物理检查和数据生成，使用新的实验目录。不要直接部署这套 small-CNN 仿真权重到实机 ResNet 入口。
4. 先完成 [三天实机计划](../../../luoshi-three-day-demo-20261024.md)；当前桌面任务没有显示 SAC 优于 BC，若要做学习收益实验，再设计可达范围内更困难的训练/测试分布及无纠正对照。

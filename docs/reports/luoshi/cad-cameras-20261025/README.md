# AG-160-95 CAD、D405/ZED Mini 与扩大训练总览

2026-10-25，分支 `wzc/luoshi-1023`。[项目总目录](../../../luoshi-work-index.md)。产物根目录：[`runs/luoshi_mujoco/cad-cameras-20261025/`](../../../../runs/luoshi_mujoco/cad-cameras-20261025/)。模型外参是用户允许的候选值，尚未实测。

本轮完成官方夹爪/相机网格接入、实际三相机安装拓扑、桌面数据扩充、BC + 两轮脚本纠正 SAC、完整接近/插入展示和实机缺项审计。**不是实机验收；真人接管数据仍为 0。** 桌面母口是单主动臂任务，原双臂持物场景本轮复验物理与专家控制，没有新训练其学习策略。

| 阶段 | 结果 | 报告 |
|---|---|---|
| 物理 | 桌面专家 20/20、碰壁/超时检查通过；原双臂场景复验通过 | [01 物理](01-physics.md)、[双臂回归](dual-check/README.md) |
| 模型与相机 | 厂家 AG95 CAD；两腕 D405 + 固定 ZED Mini；来源/哈希、parent、真实分割可见性检查 | [02 CAD 与相机](02-cad-cameras.md) |
| 控制方案 | 初始尖端间隙 152 mm → 路点 120 mm → 粗位置 37 mm → 局部策略；连续运行通过 | [03 接近与对接](03-approach-and-insertion.md) |
| 数据与学习 | 400 条示教；140 条策略/脚本接管回合；BC 10,000、SAC 累计 9,000 更新；190 个 checkpoint | [04 训练、效果与复现](04-training.md) |
| 实机计划 | 按接口、时序/依赖、失败退路三轮复查；明确接触控制、距离约束、真实奖励与桌面实机 mask 缺项 | [05 三天计划与审计](05-hardware-plan-audit.md) |

BC 与两轮 SAC 均为标准 50/50、两倍偏差 46/50，**没有观察到 SAC 成功率提升**。展示之外保留失败回合；本轮数据/模型身份变化，旧版训练结果仅作历史记录。

## 直接查看

- **[完整接近→SAC 插入视频](../../../../runs/luoshi_mujoco/cad-cameras-20261025/staged-sac/staged-rollout.mp4)**（名义准备姿态，19.2 s 仿真时间；前段已知夹具路点，后段策略）。
- [场景与真实夹爪 CAD 截图](../../../../runs/luoshi_mujoco/cad-cameras-20261025/staged-sac/final.png)、[左腕 D405 输入](../../../../runs/luoshi_mujoco/cad-cameras-20261025/left_wrist-policy.png)、[ZED Mini 输入](../../../../runs/luoshi_mujoco/cad-cameras-20261025/scene-policy.png)。
- [策略→脚本纠正视频](../../../../runs/luoshi_mujoco/cad-cameras-20261025/videos/scripted-takeover-5000.mp4)、[两倍偏差失败视频](../../../../runs/luoshi_mujoco/cad-cameras-20261025/videos/bc-challenge-failure-6036.mp4)。
- [训练曲线](../../../../runs/luoshi_mujoco/cad-cameras-20261025/training-results.png)、[全部产物/checkpoint 哈希清单](../../../../runs/luoshi_mujoco/cad-cameras-20261025/artifact-index.json)。
- [最优 BC](../../../../runs/luoshi_mujoco/cad-cameras-20261025/bc/checkpoints/step_00009700)、[最终 SAC](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round2/checkpoints/step_00009000)。
- [实机前离线预检](../../../../runs/luoshi_hil/preflight-ag160-20261025-final/report.json)，生成本地草稿 `configs/local/luoshi-ag160-rig-20261025-final.draft.json`；草稿未审核，不能直接 live。

## 检查入口

在仓库根目录、激活 Python 3.10 `hilserl` 环境后执行。复验采用新输出目录，避免改变本次证据：

```bash
python scripts/fetch_luoshi_assets.py --check-only
python scripts/verify_luoshi_table72.py --help
python scripts/verify_luoshi_rig.py --help
python scripts/verify_luoshi_mujoco.py --help
python scripts/verify_luoshi_preflight.py --help
```

报告保留执行日志、JSON 和视频。当前硬件最高优先级及现场验收入口见 [05 计划](05-hardware-plan-audit.md)，不将新 CAD 画面等同于实测机器人已经可运行。

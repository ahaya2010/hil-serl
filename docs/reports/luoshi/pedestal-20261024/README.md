# 中央立柱双臂构型检查

> 历史冻结说明：本页对应旧夹爪/旧相机版本，复现使用 commit `f5a80f1`。当前 AG-160-95-W-S CAD、D405/ZED Mini 和扩大训练见 [2026-10-25 报告](../cad-cameras-20261025/README.md)。旧产物保留，不与新域混用。

用户照片为中央立柱顶部双臂水平向外安装。用户补充轴心高 **1.3 m**、两基座原点间距 **8 cm**。现已取代此前两个竖直桌面底座，完整安装旋转同时作用于运动学、重力、控制与观测坐标；立柱本体已加入碰撞。

这是照片拓扑与用户尺寸约束下的候选模型：两基座位置为 `[-0.04,0,1.3]` / `[0.04,0,1.3]`，局部 z 轴分别朝世界 -x/+x。法兰绕轴角、左右序列号对应、其余结构尺寸仍待现场测量；不能将仿真零位当成实机安全复位姿态。AG-165-90 仍为固定工具近似。

- [参数文件](../../../../serl_robot_infra/luoshi_sim/assets/pedestal_layout.json)
- [模型、FK/Jacobian、静止与运动检查](01-model.md)
- [场景和真实渲染检查](02-scene.md)
- [控制、接触和 20 回合专家检查](03-task.md)
- [横向展开构型截图](../../../../runs/luoshi_mujoco/pedestal-20261024/mount-zero.png)
- [任务工作姿态截图](../../../../runs/luoshi_mujoco/pedestal-20261024/scene.png)
- [专家插入视频](../../../../runs/luoshi_mujoco/pedestal-20261024/expert-rollout.mp4)

检查通过：20/20 个独立初始状态专家插入完成；碰壁反例不误报成功；超时与 bootstrap 检查通过。这里只说明新构型下物理环境和专家任务可运行，尚未在本构型重新训练双臂 BC/SAC。旧构型的 19/20 与 6/10 指标仍只属于 commit `1bfe7f3`。

数据域已改为 `luoshi-ar5-w4c4a2-pedestal-mujoco-v2`，安装 JSON 参与身份哈希。旧训练数据和 checkpoint 保留在 `runs/luoshi_mujoco/20261024/`，新入口拒绝将其直接当作同一物理环境。[72 cm 桌面固定母口任务](../table72-20261024/README.md)已在另一身份和目录完成数据、脚本接管与训练。共同环境/控制代码扩展后，本页三个阶段已全部重跑通过，日志为 `runs/luoshi_mujoco/pedestal-20261024/recheck.log`。

复验：`python scripts/verify_luoshi_mujoco.py --stage all`，默认输出 `runs/luoshi_mujoco/pedestal-20261024/`。安装参数改变后需重启进程，再重做检查和数据生成。

返回：[工作总目录](../../../luoshi-work-index.md) · [三天实机计划](../../../luoshi-three-day-demo-20261024.md)

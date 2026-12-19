# 新 CAD/相机布置下的双臂持物环境回归

检查使用当前官方 AG95 夹爪 CAD、两腕 D405 与连接件上方固定 ZED Mini，保留中央立柱 1.3 m / 8 cm。

- [模型与 FK/Jacobian/静止控制](01-model.md)
- [场景与实际渲染](02-scene.md)
- [专家插入、碰撞反例、超时](03-task.md)

三阶段均通过。此处仍是物理环境/专家回归；本轮增加的 BC/SAC 训练针对桌面固定母口任务，不把两者混称为双臂协同学习。

产物位于 `runs/luoshi_mujoco/cad-cameras-20261025/dual-check/`，总日志为 `dual-check.log`。[返回 CAD/相机检查](../02-cad-cameras.md)。

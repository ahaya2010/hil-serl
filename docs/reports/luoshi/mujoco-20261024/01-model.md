# 阶段 1：官方 AR5 模型导入与检查

结论：候选模型检查通过；尚未完成与现场 W4C1C5 的机械参数核对。

来源：[RokaeRobot/rokae_ros2](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43)，Apache-2.0。使用 W4C4A2 左右臂的原始关节、质量、惯量和 STL，保留 0.001 网格单位换算。转换代码不执行 ROS/xacro 插件。缓存不入 Git，source.json 固定文件哈希。

碰撞采用各链节网格的凸包；相邻及隔一个链节的接触被排除，以处理复合腕部壳体重叠。跨臂及其他非邻接自碰撞保留。这是碰撞近似，未做 CAD 分解标定。

```json
{
  "status": "passed",
  "mujoco": "3.3.7",
  "source_commit": "d6a508c38513d4c39b2f10f14275d0e26df7fb43",
  "verified_assets": 20,
  "nq": 14,
  "nu": 14,
  "meshes": 16,
  "poses_per_arm": 100,
  "fk_max_m": 6.77599954797753e-16,
  "rotation_matrix_max": 1.4949411719084294e-15,
  "jacobian_max_error": 3.3306690738754696e-10,
  "hold_seconds": 5,
  "hold_max_joint_error_rad": 0.0,
  "motion_max_joint_error_rad": 4.913514040083555e-11,
  "warnings": 0,
  "hardware_variant_verified": false,
  "gripper": "AG-165-90 approximation"
}
```

复验：`PYTHONPATH=serl_robot_infra MUJOCO_GL=egl python scripts/verify_luoshi_mujoco.py`。在 hilserl Python 3.10 环境运行。完整 JSON：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/stage1-model.json`。

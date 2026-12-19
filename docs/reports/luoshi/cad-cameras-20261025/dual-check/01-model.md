# 阶段 1：官方 AR5 模型导入与检查

结论：候选模型检查通过；尚未完成与现场 W4C1C5 的机械参数核对。

来源：[RokaeRobot/rokae_ros2](https://github.com/RokaeRobot/rokae_ros2/tree/d6a508c38513d4c39b2f10f14275d0e26df7fb43)，Apache-2.0。使用 W4C4A2 左右臂的原始关节、质量、惯量和 STL，保留 0.001 网格单位换算。转换代码不执行 ROS/xacro 插件。缓存不入 Git，source.json 固定文件哈希。

碰撞采用各链节网格的凸包；相邻及隔一个链节的接触被排除，以处理复合腕部壳体重叠。跨臂及其他非邻接自碰撞保留。这是碰撞近似，未做 CAD 分解标定。

```json
{
  "status": "passed",
  "mujoco": "3.3.7",
  "source_commit": "d6a508c38513d4c39b2f10f14275d0e26df7fb43",
  "mounting": {
    "schema": "luoshi-mount-layout-v1",
    "name": "central-pedestal-photo-candidate",
    "calibration_status": "user-height-spacing-unverified-mount-rotation",
    "reference_image": "IMG_3178.jpeg supplied 2026-10-24",
    "world_axes": "+x right in front view, +y forward to task, +z up; arm labels are provisional",
    "mounts": {
      "left": {
        "position_m": [
          -0.04,
          0.0,
          1.3
        ],
        "rpy_deg": [
          0.0,
          -90.0,
          0.0
        ]
      },
      "right": {
        "position_m": [
          0.04,
          0.0,
          1.3
        ],
        "rpy_deg": [
          0.0,
          90.0,
          0.0
        ]
      }
    },
    "stand": {
      "column_radius_m": 0.065,
      "column_top_offset_m": 0.075,
      "foot_radius_m": 0.34,
      "shoulder_half_size_m": [
        0.04,
        0.065,
        0.055
      ]
    },
    "table": {
      "position_m": [
        0.0,
        0.66,
        0.74
      ],
      "half_size_m": [
        0.75,
        0.31,
        0.04
      ]
    },
    "task_center_m": [
      0.0,
      0.35,
      1.15
    ],
    "notes": [
      "Only central pedestal and outward horizontal mounting topology are inferred from the photo.",
      "User supplied mounting height 1.3 m and origin separation 0.08 m on 2026-10-24; these are not a surveyed SE(3) calibration.",
      "Other lengths, base-frame roll/clocking, front direction and arm serial/side assignment require measurements.",
      "The worktable is a proposed task fixture, not measured or reconstructed from the photo.",
      "AG-165-90 grippers remain approximate fixed tools; the photo does not calibrate their TCP."
    ]
  },
  "base_separation_m": 0.08,
  "verified_assets": 20,
  "nq": 14,
  "nu": 14,
  "meshes": 23,
  "poses_per_arm": 100,
  "fk_max_m": 6.77599954797753e-16,
  "rotation_matrix_max": 1.7154652299081134e-15,
  "jacobian_max_error": 2.830453926794263e-10,
  "hold_seconds": 5,
  "hold_max_joint_error_rad": 0.0,
  "motion_max_joint_error_rad": 4.846228973676148e-11,
  "warnings": 0,
  "hardware_variant_verified": false,
  "gripper": "AG-160-95-W-S / official AG95 CAD / fixed preheld"
}
```

复验：`PYTHONPATH=serl_robot_infra MUJOCO_GL=egl python scripts/verify_luoshi_mujoco.py`。在 hilserl Python 3.10 环境运行。完整 JSON：`runs/luoshi_mujoco/cad-cameras-20261025/dual-check/stage1-model.json`。

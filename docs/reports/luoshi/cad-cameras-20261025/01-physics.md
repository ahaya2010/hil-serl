# 72 cm 桌面母口：物理检查

桌面上表面严格为 0.72 m；母口朝上固定，孔口为 0.75 m（夹具高 30 mm 是明确假设）。左臂预持公头，右臂保持停放。学习策略为 6D，执行和归档扩展为 12D，右臂 6D 恒零；critic 无需为不执行的右臂动作学习价值。场景继承 1.3 m / 8 cm 中央立柱。

```json
{
  "status": "passed",
  "identity": {
    "domain": "luoshi-ar5-table72-ag160-d405-zedmini-mujoco-v4",
    "task": "table72",
    "source_hashes": {
      "source.json": "64b744791f9618aff0b2193aed79686505be27326fecd4e81a8a0b150dbba1be",
      "peripherals_source.json": "7caaca605ba2af0bf5a46835c5da0c464a22ad11e5a5d3ade87797e50dba4194",
      "sensor_rig.json": "616c326c31ac2d85a5b29d2d519153d536ac3322639ae50e0107d459205443cf",
      "end_effector.json": "41d9cdcdaa8a04e870226475eaeb0fec53c0bb1e029feb2ff157be2cffd56ccd",
      "pedestal_layout.json": "1a07a2034216f57b728a0e5960109a58a3a2697f177bf924c5d6d46860265a5b",
      "model.py": "bbbb98c07bcfbdd763f5dc9c7011ccb029541cd64d174aa0a97c145605458c43",
      "scene.py": "f4b2a0b522f5aa5fc24e51f8da53c0c234e97d36a938a01b19c0aa62621f921c",
      "controller.py": "64e602ed01cb93ff051cb6622414b1cd3f5e0dab905155ffcd134451f7aa60ff",
      "env.py": "07c23e3ade6221157ea8b4e3d2e7285e6c0963c6bacfeada7e21dbd4c15c11ff",
      "layout.py": "a7b8b8ec1c1ce9645af4802073bfc3b4fc4e6abc76012c0d9fa4238ee2cea423",
      "__init__.py": "0e5e4dfa07b4035ee6b20f2bcd88459a3100d08af22f4daac1402dc913f7e2cd",
      "gripper_model.py": "5a095c73c47844852d676abaa32a34e70545b7ae7b563d3e3f252854ac976940",
      "sensors.py": "916085655b37d31d245b8d1dc3c37a4bfe171c7c9e2e7805a0416d831dac4ab0",
      "table_task.py": "9ade7a1007017efac5be70d407aecfb932c7c6b6057e64dd7adf7f4d123e7a23",
      "table72_task.json": "6fc85712ec85aa0d2ef9ced9398c687824aff8fc32ebea7e7e289efe5889e35a"
    },
    "mujoco": "3.3.7",
    "mounting": "central-pedestal-photo-candidate",
    "mounting_calibration": "user-height-spacing-unverified-mount-rotation",
    "hardware_compatible": false,
    "gripper_calibrated": false,
    "gripper_model": "AG-160-95-W-S",
    "sensor_rig": "two-wrist-D405-fixed-shoulder-ZED-Mini",
    "sha256": "eb0106e0ae79b3fed33dec710f3a3d899c06efe431290d547378bf148eeefc30"
  },
  "config": {
    "schema": "luoshi-table72-cad-rig-v2",
    "tabletop_height_m": 0.72,
    "socket_mouth_world_m": [
      0.0,
      0.45,
      0.75
    ],
    "socket_rotation_rpy_deg": [
      0.0,
      0.0,
      0.0
    ],
    "left_initial_tcp_world_m": [
      0.0,
      0.45,
      0.815
    ],
    "left_initial_rpy_deg": [
      0.0,
      180.0,
      0.0
    ],
    "right_park_q_rad": [
      0.7,
      -1.0,
      0.0,
      2.0,
      0.0,
      -0.5,
      0.0
    ],
    "active_arm": "left",
    "reset_translation_half_range_m": [
      0.012,
      0.012,
      0.008
    ],
    "reset_rotation_half_range_rad": 0.035,
    "notes": [
      "User specified table top at 0.72 m, not table center.",
      "Socket is fixed upright; assumed fixture raises mouth 30 mm above table.",
      "Right arm remains physically simulated under position hold; right action commands are masked to zero.",
      "Official AG95 family CAD, reported hardware AG-160-95-W-S, fixed preheld mimic pose; not grasp dynamics or measured TCP."
    ]
  },
  "actual_tabletop_m": 0.7200000000000001,
  "socket_mouth_m": [
    0.0,
    0.45,
    0.75
  ],
  "expert_successes": 20,
  "expert_episodes": 20,
  "outcomes": [
    {
      "seed": 200,
      "steps": 46,
      "success": true,
      "failure": null
    },
    {
      "seed": 201,
      "steps": 51,
      "success": true,
      "failure": null
    },
    {
      "seed": 202,
      "steps": 49,
      "success": true,
      "failure": null
    },
    {
      "seed": 203,
      "steps": 46,
      "success": true,
      "failure": null
    },
    {
      "seed": 204,
      "steps": 52,
      "success": true,
      "failure": null
    },
    {
      "seed": 205,
      "steps": 49,
      "success": true,
      "failure": null
    },
    {
      "seed": 206,
      "steps": 51,
      "success": true,
      "failure": null
    },
    {
      "seed": 207,
      "steps": 55,
      "success": true,
      "failure": null
    },
    {
      "seed": 208,
      "steps": 48,
      "success": true,
      "failure": null
    },
    {
      "seed": 209,
      "steps": 53,
      "success": true,
      "failure": null
    },
    {
      "seed": 210,
      "steps": 44,
      "success": true,
      "failure": null
    },
    {
      "seed": 211,
      "steps": 40,
      "success": true,
      "failure": null
    },
    {
      "seed": 212,
      "steps": 44,
      "success": true,
      "failure": null
    },
    {
      "seed": 213,
      "steps": 44,
      "success": true,
      "failure": null
    },
    {
      "seed": 214,
      "steps": 44,
      "success": true,
      "failure": null
    },
    {
      "seed": 215,
      "steps": 51,
      "success": true,
      "failure": null
    },
    {
      "seed": 216,
      "steps": 49,
      "success": true,
      "failure": null
    },
    {
      "seed": 217,
      "steps": 54,
      "success": true,
      "failure": null
    },
    {
      "seed": 218,
      "steps": 49,
      "success": true,
      "failure": null
    },
    {
      "seed": 219,
      "steps": 48,
      "success": true,
      "failure": null
    }
  ],
  "max_right_joint_drift_rad": 0.0,
  "inactive_action_mask_verified": true,
  "socket_position_constant": true,
  "collision_peak_n": 16.778636548021925,
  "wall_collision_false_success": false,
  "timeout_truncated": true,
  "policy_action_dim": 6,
  "archived_executed_action_dim": 12,
  "images": "actual MuJoCo RGB"
}
```

# 72 cm 桌面母口：物理检查

桌面上表面严格为 0.72 m；母口朝上固定，孔口为 0.75 m（夹具高 30 mm 是明确假设）。左臂预持公头，右臂保持停放。学习策略为 6D，执行和归档扩展为 12D，右臂 6D 恒零；critic 无需为不执行的右臂动作学习价值。场景继承 1.3 m / 8 cm 中央立柱。

```json
{
  "status": "passed",
  "identity": {
    "domain": "luoshi-ar5-table72-mujoco-v3",
    "task": "table72",
    "source_hashes": {
      "source.json": "64b744791f9618aff0b2193aed79686505be27326fecd4e81a8a0b150dbba1be",
      "pedestal_layout.json": "1a07a2034216f57b728a0e5960109a58a3a2697f177bf924c5d6d46860265a5b",
      "model.py": "bbbb98c07bcfbdd763f5dc9c7011ccb029541cd64d174aa0a97c145605458c43",
      "scene.py": "5dff8610950375fc87538084f87d318d8b9470753ed03ababa2e4b07b7394cb1",
      "controller.py": "64e602ed01cb93ff051cb6622414b1cd3f5e0dab905155ffcd134451f7aa60ff",
      "env.py": "184cef73eca9cbe96d7f0f670eb4f20b3eac9622fe792c601c4991b1b322a16e",
      "layout.py": "a7b8b8ec1c1ce9645af4802073bfc3b4fc4e6abc76012c0d9fa4238ee2cea423",
      "__init__.py": "c7101c9f55b04de407959300f7b9d564ce560dcbd248120509dc69acfffe9003",
      "table_task.py": "4b8813b18bbb41309737ce331996f6be789e19e1312f94ee6933449b366fa085",
      "table72_task.json": "e98e622ae11d4136314227d85c317323362d0bebc1dd87e0ce8ed39c9ec897de"
    },
    "mujoco": "3.3.7",
    "mounting": "central-pedestal-photo-candidate",
    "mounting_calibration": "user-height-spacing-unverified-mount-rotation",
    "hardware_compatible": false,
    "gripper_calibrated": false,
    "sha256": "ea7a506d9ac10c6dea135e3cb47407f982bac1003d2d9bc7d1e0953c08cfbefa"
  },
  "config": {
    "schema": "luoshi-table72-v1",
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
      0.009,
      0.009,
      0.006
    ],
    "reset_rotation_half_range_rad": 0.025,
    "notes": [
      "User specified table top at 0.72 m, not table center.",
      "Socket is fixed upright; assumed fixture raises mouth 30 mm above table.",
      "Right arm remains physically simulated under position hold; right action commands are masked to zero.",
      "AG-165-90 is a fixed preheld approximation; no grasp dynamics or real hardware acceptance is claimed."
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
      "steps": 47,
      "success": true,
      "failure": null
    },
    {
      "seed": 201,
      "steps": 45,
      "success": true,
      "failure": null
    },
    {
      "seed": 202,
      "steps": 47,
      "success": true,
      "failure": null
    },
    {
      "seed": 203,
      "steps": 42,
      "success": true,
      "failure": null
    },
    {
      "seed": 204,
      "steps": 53,
      "success": true,
      "failure": null
    },
    {
      "seed": 205,
      "steps": 48,
      "success": true,
      "failure": null
    },
    {
      "seed": 206,
      "steps": 56,
      "success": true,
      "failure": null
    },
    {
      "seed": 207,
      "steps": 49,
      "success": true,
      "failure": null
    },
    {
      "seed": 208,
      "steps": 43,
      "success": true,
      "failure": null
    },
    {
      "seed": 209,
      "steps": 47,
      "success": true,
      "failure": null
    },
    {
      "seed": 210,
      "steps": 50,
      "success": true,
      "failure": null
    },
    {
      "seed": 211,
      "steps": 43,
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
      "steps": 51,
      "success": true,
      "failure": null
    },
    {
      "seed": 214,
      "steps": 40,
      "success": true,
      "failure": null
    },
    {
      "seed": 215,
      "steps": 50,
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
      "steps": 48,
      "success": true,
      "failure": null
    },
    {
      "seed": 219,
      "steps": 47,
      "success": true,
      "failure": null
    }
  ],
  "max_right_joint_drift_rad": 0.0,
  "inactive_action_mask_verified": true,
  "socket_position_constant": true,
  "collision_peak_n": 16.12447974234791,
  "wall_collision_false_success": false,
  "timeout_truncated": true,
  "policy_action_dim": 6,
  "archived_executed_action_dim": 12,
  "images": "actual MuJoCo RGB"
}
```

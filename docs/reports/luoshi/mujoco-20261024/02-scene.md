# 阶段 2：双臂场景与真实渲染

检查通过。视频是逐步积分的 MuJoCo 专家控制 rollout，非 AI 生成、非灰色 mock。左右腕相机及场景相机均输出实际 RGB。桌面/安装位是候选布置；AG-165-90 用固定预持工具近似（假设质量 0.9 kg），没有标定指尖、开合或夹持摩擦。插座由四面墙和底面构成，保留真实孔隙。复验：`python scripts/verify_luoshi_mujoco.py --stage scene`。

```json
{
  "status": "passed",
  "identity": {
    "domain": "luoshi-ar5-w4c4a2-mujoco-v1",
    "source_hashes": {
      "source.json": "64b744791f9618aff0b2193aed79686505be27326fecd4e81a8a0b150dbba1be",
      "model.py": "9ae070f564ce0536533e3f4fb489cdbd715716040e31d343ca9678d9f4ed3080",
      "scene.py": "b6f927c390576e0342f38fe67865c6acddf46c77d6a733ab4adb1ffb019af098",
      "controller.py": "74667ef9b2360258f7d8abdda9ee43491c501d8d0d423e92b601cd28056f0fe1",
      "env.py": "ee4bfb6a2e89c17c92c46f31f6a97c9259cce18b9b322c0381833ea02364254c",
      "__init__.py": "c4cd90775565f361e12e4dcc55708554283a130e05d673a030756a9891757dc1"
    },
    "mujoco": "3.3.7",
    "hardware_compatible": false,
    "gripper_calibrated": false,
    "sha256": "d3931329a6220c8a2fe71653478b153e448bbc0b4eb0c8dfeb7985574f47a355"
  },
  "cameras": [
    "left_wrist",
    "right_wrist",
    "scene"
  ],
  "observations": {
    "state": [
      1,
      105
    ],
    "left_wrist": [
      1,
      128,
      128,
      3
    ],
    "right_wrist": [
      1,
      128,
      128,
      3
    ],
    "scene": [
      1,
      128,
      128,
      3
    ]
  },
  "frames": 55,
  "fps": 20,
  "expert_success": true,
  "final_geometry": {
    "depth_m": 0.013993538583046665,
    "lateral_m": 0.0001426877223539757,
    "tilt_rad": 0.00046028608494772135,
    "shaft_clear": true,
    "tip_socket": [
      1.954335969069137e-05,
      -0.00014134299842074073,
      -0.013993538583046665
    ]
  },
  "screenshot": "/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/scene.png",
  "video": "/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/20261024/expert-rollout.mp4"
}
```

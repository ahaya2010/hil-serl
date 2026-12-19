# 阶段 2：双臂场景与真实渲染

检查通过。视频是逐步积分的 MuJoCo 专家控制 rollout，非 AI 生成、非灰色 mock。左右腕相机及场景相机均输出实际 RGB。中央立柱双臂按用户提供的 1.3 m 高度、8 cm 原点间距建立；横向安装旋转、法兰绕轴角、左右身份及立柱/桌子其他尺寸仍为照片近似；AG-165-90 用固定预持工具近似（假设质量 0.9 kg），没有标定指尖、开合或夹持摩擦。插座由四面墙和底面构成，保留真实孔隙。复验：`python scripts/verify_luoshi_mujoco.py --stage scene`。

```json
{
  "status": "passed",
  "identity": {
    "domain": "luoshi-ar5-w4c4a2-pedestal-mujoco-v2",
    "task": "dual_preheld",
    "source_hashes": {
      "source.json": "64b744791f9618aff0b2193aed79686505be27326fecd4e81a8a0b150dbba1be",
      "pedestal_layout.json": "1a07a2034216f57b728a0e5960109a58a3a2697f177bf924c5d6d46860265a5b",
      "model.py": "bbbb98c07bcfbdd763f5dc9c7011ccb029541cd64d174aa0a97c145605458c43",
      "scene.py": "5dff8610950375fc87538084f87d318d8b9470753ed03ababa2e4b07b7394cb1",
      "controller.py": "64e602ed01cb93ff051cb6622414b1cd3f5e0dab905155ffcd134451f7aa60ff",
      "env.py": "184cef73eca9cbe96d7f0f670eb4f20b3eac9622fe792c601c4991b1b322a16e",
      "layout.py": "a7b8b8ec1c1ce9645af4802073bfc3b4fc4e6abc76012c0d9fa4238ee2cea423",
      "__init__.py": "c7101c9f55b04de407959300f7b9d564ce560dcbd248120509dc69acfffe9003"
    },
    "mujoco": "3.3.7",
    "mounting": "central-pedestal-photo-candidate",
    "mounting_calibration": "user-height-spacing-unverified-mount-rotation",
    "hardware_compatible": false,
    "gripper_calibrated": false,
    "sha256": "b151bfa00bdb635c899dae9e2c6ae9d9e6c35b6ea5726f31ad83f18df3704c4a"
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
    "depth_m": 0.01400670463370146,
    "lateral_m": 0.00014232668156363598,
    "tilt_rad": 0.000523148339495806,
    "shaft_clear": true,
    "tip_socket": [
      4.158721573837335e-05,
      -0.00013611534730531541,
      -0.01400670463370146
    ]
  },
  "screenshot": "/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/pedestal-20261024/scene.png",
  "video": "/home/operator/Workspace/vla/hil-serl/runs/luoshi_mujoco/pedestal-20261024/expert-rollout.mp4"
}
```

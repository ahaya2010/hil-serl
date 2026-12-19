# 阶段 2：双臂场景与真实渲染

检查通过。视频是逐步积分的 MuJoCo 专家控制 rollout，非 AI 生成、非灰色 mock。左右腕相机及场景相机均输出实际 RGB。中央立柱双臂按用户提供的 1.3 m 高度、8 cm 原点间距建立；横向安装旋转、法兰绕轴角、左右身份及立柱/桌子其他尺寸仍为照片近似；夹爪采用官方 AG95 CAD（现场型号 AG-160-95-W-S），固定指关节预持；工具 TCP、夹指及夹持摩擦尚未实测。旧 layout.notes 中的型号说明属于历史元数据，以当前 identity 为准。插座由四面墙和底面构成，保留真实孔隙。复验：`python scripts/verify_luoshi_mujoco.py --stage scene`。

```json
{
  "status": "passed",
  "identity": {
    "domain": "luoshi-ar5-w4c4a2-ag160-rig-mujoco-v3",
    "task": "dual_preheld",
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
      "sensors.py": "916085655b37d31d245b8d1dc3c37a4bfe171c7c9e2e7805a0416d831dac4ab0"
    },
    "mujoco": "3.3.7",
    "mounting": "central-pedestal-photo-candidate",
    "mounting_calibration": "user-height-spacing-unverified-mount-rotation",
    "hardware_compatible": false,
    "gripper_calibrated": false,
    "gripper_model": "AG-160-95-W-S",
    "sensor_rig": "two-wrist-D405-fixed-shoulder-ZED-Mini",
    "sha256": "cb34d07b5e50bd3113da261e38eecff5f19512fba43bb31329cca953f0051b3c"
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
    "depth_m": 0.014009175063931357,
    "lateral_m": 0.0001863916636782685,
    "tilt_rad": 0.0005813954911830124,
    "shaft_clear": true,
    "tip_socket": [
      6.0611983579224225e-05,
      -0.00017626128257602298,
      -0.014009175063931357
    ]
  },
  "screenshot": "runs/luoshi_mujoco/cad-cameras-20261025/dual-check/scene.png",
  "video": "runs/luoshi_mujoco/cad-cameras-20261025/dual-check/expert-rollout.mp4"
}
```

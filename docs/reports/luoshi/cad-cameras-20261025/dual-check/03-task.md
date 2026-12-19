# 阶段 3：控制、接触与插入任务

12 维世界坐标 Cartesian delta，经 DLS IK、限速关节参考与限力矩 PD 执行；每次动作积分 25 × 2 ms，不在 step 中写 qpos。105 维状态使用各臂基座坐标与左右 TCP 相对位姿。成功要求矩形轴包络过孔、深度 12–19 mm、位置/角度误差门限和连续 4 步驻留。几何自动标签来自仿真真值，不能当实机视觉分类器。奖励为势函数差、步长代价和终局奖惩；超时仅 truncated，成功/碰撞失败才 terminated。接触峰值逐物理子步检查。复验：`python scripts/verify_luoshi_mujoco.py --stage task`。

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
  "expert_successes": 20,
  "expert_episodes": 20,
  "episodes": [
    {
      "seed": 200,
      "success": true,
      "steps": 50,
      "failure": null,
      "geometry": {
        "depth_m": 0.014003716876744848,
        "lateral_m": 0.00011768524208297412,
        "tilt_rad": 0.00036770793011278594,
        "shaft_clear": true,
        "tip_socket": [
          3.449426644264849e-05,
          -0.00011251649562047246,
          -0.014003716876744848
        ]
      }
    },
    {
      "seed": 201,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009400165388397,
        "lateral_m": 0.00018783458341581377,
        "tilt_rad": 0.000586260231674604,
        "shaft_clear": true,
        "tip_socket": [
          5.9248051078334656e-05,
          -0.00017824561472981978,
          -0.014009400165388397
        ]
      }
    },
    {
      "seed": 202,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014007744793720548,
        "lateral_m": 0.00016590816650782617,
        "tilt_rad": 0.0005187865628951095,
        "shaft_clear": true,
        "tip_socket": [
          4.815908064658659e-05,
          -0.00015876467700740032,
          -0.014007744793720548
        ]
      }
    },
    {
      "seed": 203,
      "success": true,
      "steps": 42,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006937075970146,
        "lateral_m": 0.00016037536110436078,
        "tilt_rad": 0.0005022690288085899,
        "shaft_clear": true,
        "tip_socket": [
          4.381927806968402e-05,
          -0.00015427289884748334,
          -0.014006937075970146
        ]
      }
    },
    {
      "seed": 204,
      "success": true,
      "steps": 51,
      "failure": null,
      "geometry": {
        "depth_m": 0.01400371718275379,
        "lateral_m": 0.00011773048269735984,
        "tilt_rad": 0.0003678649364757426,
        "shaft_clear": true,
        "tip_socket": [
          3.441603165281657e-05,
          -0.00011258775831068701,
          -0.01400371718275379
        ]
      }
    },
    {
      "seed": 205,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009394411482717,
        "lateral_m": 0.00018778292667913702,
        "tilt_rad": 0.0005860842177481039,
        "shaft_clear": true,
        "tip_socket": [
          5.9297951197410827e-05,
          -0.0001781745788151936,
          -0.014009394411482717
        ]
      }
    },
    {
      "seed": 206,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009165981858833,
        "lateral_m": 0.00018629012451308884,
        "tilt_rad": 0.000581073939582697,
        "shaft_clear": true,
        "tip_socket": [
          6.0604504990845735e-05,
          -0.00017615647721817298,
          -0.014009165981858833
        ]
      }
    },
    {
      "seed": 207,
      "success": true,
      "steps": 53,
      "failure": null,
      "geometry": {
        "depth_m": 0.014002966120411667,
        "lateral_m": 0.00011859373867419326,
        "tilt_rad": 0.0003722622053540225,
        "shaft_clear": true,
        "tip_socket": [
          2.705673351895541e-05,
          -0.0001154660470614937,
          -0.014002966120411667
        ]
      }
    },
    {
      "seed": 208,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014003668283456377,
        "lateral_m": 0.0001169773309206344,
        "tilt_rad": 0.0003654352652495112,
        "shaft_clear": true,
        "tip_socket": [
          3.464218337656553e-05,
          -0.00011173009925807825,
          -0.014003668283456377
        ]
      }
    },
    {
      "seed": 209,
      "success": true,
      "steps": 53,
      "failure": null,
      "geometry": {
        "depth_m": 0.014003715656648015,
        "lateral_m": 0.00011739323323306726,
        "tilt_rad": 0.00036666080975374446,
        "shaft_clear": true,
        "tip_socket": [
          3.523180018076194e-05,
          -0.0001119816568235003,
          -0.014003715656648015
        ]
      }
    },
    {
      "seed": 210,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009257816299418,
        "lateral_m": 0.0001870294718127211,
        "tilt_rad": 0.0005834603564160582,
        "shaft_clear": true,
        "tip_socket": [
          6.039980098293717e-05,
          -0.00017700815621820093,
          -0.014009257816299418
        ]
      }
    },
    {
      "seed": 211,
      "success": true,
      "steps": 50,
      "failure": null,
      "geometry": {
        "depth_m": 0.014004373857958184,
        "lateral_m": 0.00018573005760796476,
        "tilt_rad": 0.0005892457213822174,
        "shaft_clear": true,
        "tip_socket": [
          3.83194918903445e-05,
          -0.00018173406626255774,
          -0.014004373857958184
        ]
      }
    },
    {
      "seed": 212,
      "success": true,
      "steps": 49,
      "failure": null,
      "geometry": {
        "depth_m": 0.014007101905640713,
        "lateral_m": 0.00018793693307197587,
        "tilt_rad": 0.0005917124208698863,
        "shaft_clear": true,
        "tip_socket": [
          4.592785161672885e-05,
          -0.00018223864370207565,
          -0.014007101905640713
        ]
      }
    },
    {
      "seed": 213,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009391845697267,
        "lateral_m": 0.0001876552720078089,
        "tilt_rad": 0.0005857182545789597,
        "shaft_clear": true,
        "tip_socket": [
          5.910937647250626e-05,
          -0.00017810273081948031,
          -0.014009391845697267
        ]
      }
    },
    {
      "seed": 214,
      "success": true,
      "steps": 54,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009352660629148,
        "lateral_m": 0.00018759400744372103,
        "tilt_rad": 0.0005853696026143324,
        "shaft_clear": true,
        "tip_socket": [
          5.9823874842430804e-05,
          -0.00017779936903046658,
          -0.014009352660629148
        ]
      }
    },
    {
      "seed": 215,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014008912496922767,
        "lateral_m": 0.0001860593324837224,
        "tilt_rad": 0.0005801184023610118,
        "shaft_clear": true,
        "tip_socket": [
          6.212169054439136e-05,
          -0.00017538235592041534,
          -0.014008912496922767
        ]
      }
    },
    {
      "seed": 216,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.01400935219941676,
        "lateral_m": 0.00018751010507592298,
        "tilt_rad": 0.0005851234256585341,
        "shaft_clear": true,
        "tip_socket": [
          5.971941918892141e-05,
          -0.00017774597176116696,
          -0.01400935219941676
        ]
      }
    },
    {
      "seed": 217,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009392706446426,
        "lateral_m": 0.00018755123981818736,
        "tilt_rad": 0.0005854505403538631,
        "shaft_clear": true,
        "tip_socket": [
          5.8822311235272845e-05,
          -0.00017808818955304114,
          -0.014009392706446426
        ]
      }
    },
    {
      "seed": 218,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009137723399923,
        "lateral_m": 0.00018669751428288304,
        "tilt_rad": 0.0005822751243423416,
        "shaft_clear": true,
        "tip_socket": [
          6.116561388622762e-05,
          -0.00017639367765690537,
          -0.014009137723399923
        ]
      }
    },
    {
      "seed": 219,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.01400914833864081,
        "lateral_m": 0.00018686630677733967,
        "tilt_rad": 0.0005828016643490323,
        "shaft_clear": true,
        "tip_socket": [
          6.12191903624894e-05,
          -0.00017655375198495247,
          -0.01400914833864081
        ]
      }
    }
  ],
  "timeout_truncated": true,
  "timeout_bootstrap_mask": 1,
  "wall_collision_peak_n": 2.3335210003984654,
  "wall_collision_success": false,
  "action_dim": 12,
  "state_dim": 105,
  "physics_hz": 500,
  "policy_hz": 20
}
```

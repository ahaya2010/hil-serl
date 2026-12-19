# 阶段 3：控制、接触与插入任务

12 维世界坐标 Cartesian delta，经 DLS IK、限速关节参考与限力矩 PD 执行；每次动作积分 25 × 2 ms，不在 step 中写 qpos。105 维状态使用各臂基座坐标与左右 TCP 相对位姿。成功要求矩形轴包络过孔、深度 12–19 mm、位置/角度误差门限和连续 4 步驻留。几何自动标签来自仿真真值，不能当实机视觉分类器。奖励为势函数差、步长代价和终局奖惩；超时仅 truncated，成功/碰撞失败才 terminated。接触峰值逐物理子步检查。复验：`python scripts/verify_luoshi_mujoco.py --stage task`。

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
  "expert_successes": 20,
  "expert_episodes": 20,
  "episodes": [
    {
      "seed": 200,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.013872716197684331,
        "lateral_m": 0.0004007287209766625,
        "tilt_rad": 0.0014698913470787864,
        "shaft_clear": true,
        "tip_socket": [
          0.0001776825318779791,
          -0.0003591829974832087,
          -0.013872716197684331
        ]
      }
    },
    {
      "seed": 201,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014007315674865921,
        "lateral_m": 0.00014230052733452784,
        "tilt_rad": 0.0005205104657680727,
        "shaft_clear": true,
        "tip_socket": [
          4.751945050561664e-05,
          -0.00013413180794773832,
          -0.014007315674865921
        ]
      }
    },
    {
      "seed": 202,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014009568501460614,
        "lateral_m": 0.0001933402712449396,
        "tilt_rad": 0.0007050091281667048,
        "shaft_clear": true,
        "tip_socket": [
          5.8801766245149275e-05,
          -0.0001841814669599459,
          -0.014009568501460614
        ]
      }
    },
    {
      "seed": 203,
      "success": true,
      "steps": 47,
      "failure": null,
      "geometry": {
        "depth_m": 0.01400654663761097,
        "lateral_m": 0.00014270000441647974,
        "tilt_rad": 0.0005249908500362896,
        "shaft_clear": true,
        "tip_socket": [
          4.083379579607662e-05,
          -0.0001367329235456759,
          -0.01400654663761097
        ]
      }
    },
    {
      "seed": 204,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.014011046392319313,
        "lateral_m": 0.00022701532163763328,
        "tilt_rad": 0.0008206075267000964,
        "shaft_clear": true,
        "tip_socket": [
          8.240009869470558e-05,
          -0.00021153292886295712,
          -0.014011046392319313
        ]
      }
    },
    {
      "seed": 205,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014007306307815172,
        "lateral_m": 0.00014217003387339175,
        "tilt_rad": 0.0005200833875493038,
        "shaft_clear": true,
        "tip_socket": [
          4.7353573995241764e-05,
          -0.00013405207033626346,
          -0.014007306307815172
        ]
      }
    },
    {
      "seed": 206,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006199635859327,
        "lateral_m": 0.00014216604406464006,
        "tilt_rad": 0.0005239430700094137,
        "shaft_clear": true,
        "tip_socket": [
          3.9289892731005015e-05,
          -0.0001366290174676496,
          -0.014006199635859327
        ]
      }
    },
    {
      "seed": 207,
      "success": true,
      "steps": 50,
      "failure": null,
      "geometry": {
        "depth_m": 0.014010899557555249,
        "lateral_m": 0.00022650524545309145,
        "tilt_rad": 0.000818776143838253,
        "shaft_clear": true,
        "tip_socket": [
          8.277041318788398e-05,
          -0.0002108404252473234,
          -0.014010899557555249
        ]
      }
    },
    {
      "seed": 208,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014007197657761324,
        "lateral_m": 0.00014199010137100863,
        "tilt_rad": 0.0005201557977927763,
        "shaft_clear": true,
        "tip_socket": [
          4.523079230564992e-05,
          -0.00013459332938430666,
          -0.014007197657761324
        ]
      }
    },
    {
      "seed": 209,
      "success": true,
      "steps": 51,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006239211949847,
        "lateral_m": 0.00014229551181859973,
        "tilt_rad": 0.0005243197187469276,
        "shaft_clear": true,
        "tip_socket": [
          3.946495740499405e-05,
          -0.00013671331252200445,
          -0.014006239211949847
        ]
      }
    },
    {
      "seed": 210,
      "success": true,
      "steps": 47,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006454353336806,
        "lateral_m": 0.0001423708434528166,
        "tilt_rad": 0.0005240221459419404,
        "shaft_clear": true,
        "tip_socket": [
          4.038388821826896e-05,
          -0.0001365232531030548,
          -0.014006454353336806
        ]
      }
    },
    {
      "seed": 211,
      "success": true,
      "steps": 50,
      "failure": null,
      "geometry": {
        "depth_m": 0.014007276517603473,
        "lateral_m": 0.00014193075348571598,
        "tilt_rad": 0.0005188504921700754,
        "shaft_clear": true,
        "tip_socket": [
          4.870408696581864e-05,
          -0.00013331260517238815,
          -0.014007276517603473
        ]
      }
    },
    {
      "seed": 212,
      "success": true,
      "steps": 49,
      "failure": null,
      "geometry": {
        "depth_m": 0.014004028485086693,
        "lateral_m": 0.00014092502148382966,
        "tilt_rad": 0.0005245934502351108,
        "shaft_clear": true,
        "tip_socket": [
          3.258394186358186e-05,
          -0.00013710633979816022,
          -0.014004028485086693
        ]
      }
    },
    {
      "seed": 213,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.01400641699623533,
        "lateral_m": 0.00014246877948193216,
        "tilt_rad": 0.0005244877484581115,
        "shaft_clear": true,
        "tip_socket": [
          4.0228801856313365e-05,
          -0.00013667112580306381,
          -0.01400641699623533
        ]
      }
    },
    {
      "seed": 214,
      "success": true,
      "steps": 53,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006516606938663,
        "lateral_m": 0.0001425287268537575,
        "tilt_rad": 0.0005244373307809807,
        "shaft_clear": true,
        "tip_socket": [
          4.068017129803282e-05,
          -0.00013660000600920823,
          -0.014006516606938663
        ]
      }
    },
    {
      "seed": 215,
      "success": true,
      "steps": 44,
      "failure": null,
      "geometry": {
        "depth_m": 0.013996248346929476,
        "lateral_m": 0.00021445677668253883,
        "tilt_rad": 0.0008181668507396778,
        "shaft_clear": true,
        "tip_socket": [
          3.7392006712229544e-05,
          -0.00021117184210755208,
          -0.013996248346929476
        ]
      }
    },
    {
      "seed": 216,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006392980604862,
        "lateral_m": 0.0001424154315952518,
        "tilt_rad": 0.0005243548137432097,
        "shaft_clear": true,
        "tip_socket": [
          4.011906537976608e-05,
          -0.0001366477798923784,
          -0.014006392980604862
        ]
      }
    },
    {
      "seed": 217,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.014006394094044246,
        "lateral_m": 0.00014241320955084045,
        "tilt_rad": 0.0005243434108319946,
        "shaft_clear": true,
        "tip_socket": [
          4.012368629044455e-05,
          -0.00013664410727520445,
          -0.014006394094044246
        ]
      }
    },
    {
      "seed": 218,
      "success": true,
      "steps": 42,
      "failure": null,
      "geometry": {
        "depth_m": 0.013930465680891818,
        "lateral_m": 0.00048052298077449254,
        "tilt_rad": 0.0017285575321512282,
        "shaft_clear": true,
        "tip_socket": [
          0.0001868424572840703,
          -0.00044271009838093114,
          -0.013930465680891818
        ]
      }
    },
    {
      "seed": 219,
      "success": true,
      "steps": 47,
      "failure": null,
      "geometry": {
        "depth_m": 0.01400672363580007,
        "lateral_m": 0.00014265700806352703,
        "tilt_rad": 0.0005243250923950705,
        "shaft_clear": true,
        "tip_socket": [
          4.1702945517412224e-05,
          -0.00013642538724448967,
          -0.01400672363580007
        ]
      }
    }
  ],
  "timeout_truncated": true,
  "timeout_bootstrap_mask": 1,
  "wall_collision_peak_n": 3.1236725421439586,
  "wall_collision_success": false,
  "action_dim": 12,
  "state_dim": 105,
  "physics_hz": 500,
  "policy_hz": 20
}
```

# 阶段 3：控制、接触与插入任务

12 维世界坐标 Cartesian delta，经 DLS IK、限速关节参考与限力矩 PD 执行；每次动作积分 25 × 2 ms，不在 step 中写 qpos。105 维状态使用各臂基座坐标与左右 TCP 相对位姿。成功要求矩形轴包络过孔、深度 12–19 mm、位置/角度误差门限和连续 4 步驻留。几何自动标签来自仿真真值，不能当实机视觉分类器。奖励为势函数差、步长代价和终局奖惩；超时仅 truncated，成功/碰撞失败才 terminated。接触峰值逐物理子步检查。复验：`python scripts/verify_luoshi_mujoco.py --stage task`。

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
  "expert_successes": 20,
  "expert_episodes": 20,
  "episodes": [
    {
      "seed": 200,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.013996047054525663,
        "lateral_m": 0.00013800925639774377,
        "tilt_rad": 0.00041793986864078727,
        "shaft_clear": true,
        "tip_socket": [
          2.08366927502285e-05,
          -0.00013642722267454818,
          -0.013996047054525663
        ]
      }
    },
    {
      "seed": 201,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993623214885915,
        "lateral_m": 0.0001422572038857589,
        "tilt_rad": 0.0004575567845519516,
        "shaft_clear": true,
        "tip_socket": [
          1.987514395491982e-05,
          -0.0001408619562201434,
          -0.013993623214885915
        ]
      }
    },
    {
      "seed": 202,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.013992825688139175,
        "lateral_m": 0.00018438128528205718,
        "tilt_rad": 0.0005765510938418552,
        "shaft_clear": true,
        "tip_socket": [
          2.7722197027994177e-05,
          -0.00018228532073155104,
          -0.013992825688139175
        ]
      }
    },
    {
      "seed": 203,
      "success": true,
      "steps": 42,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993586750777198,
        "lateral_m": 0.00012131228278203204,
        "tilt_rad": 0.0003958055920518383,
        "shaft_clear": true,
        "tip_socket": [
          1.62138921721467e-05,
          -0.00012022387306362121,
          -0.013993586750777198
        ]
      }
    },
    {
      "seed": 204,
      "success": true,
      "steps": 44,
      "failure": null,
      "geometry": {
        "depth_m": 0.01399385000485317,
        "lateral_m": 0.00012643140965408071,
        "tilt_rad": 0.0004061557196707632,
        "shaft_clear": true,
        "tip_socket": [
          1.823559079555246e-05,
          -0.00012510941041926117,
          -0.01399385000485317
        ]
      }
    },
    {
      "seed": 205,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993768085274345,
        "lateral_m": 0.00014239143743292765,
        "tilt_rad": 0.00045573222471162066,
        "shaft_clear": true,
        "tip_socket": [
          2.0435593012158882e-05,
          -0.0001409173800226812,
          -0.013993768085274345
        ]
      }
    },
    {
      "seed": 206,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993920673907274,
        "lateral_m": 0.0001423196873073457,
        "tilt_rad": 0.0004534169431580464,
        "shaft_clear": true,
        "tip_socket": [
          2.0851067131962902e-05,
          -0.00014078397065972757,
          -0.013993920673907274
        ]
      }
    },
    {
      "seed": 207,
      "success": true,
      "steps": 51,
      "failure": null,
      "geometry": {
        "depth_m": 0.01399442267480206,
        "lateral_m": 0.000141486656061223,
        "tilt_rad": 0.0004448514456975925,
        "shaft_clear": true,
        "tip_socket": [
          2.1556903024451373e-05,
          -0.000139834808883129,
          -0.01399442267480206
        ]
      }
    },
    {
      "seed": 208,
      "success": true,
      "steps": 40,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993710717462148,
        "lateral_m": 0.00014158387387040679,
        "tilt_rad": 0.0004541345743405741,
        "shaft_clear": true,
        "tip_socket": [
          2.012019246903188e-05,
          -0.0001401469628467216,
          -0.013993710717462148
        ]
      }
    },
    {
      "seed": 209,
      "success": true,
      "steps": 51,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993974968876508,
        "lateral_m": 0.00014220318800646232,
        "tilt_rad": 0.00045235771929908364,
        "shaft_clear": true,
        "tip_socket": [
          2.0959725548539848e-05,
          -0.00014065005006800088,
          -0.013993974968876508
        ]
      }
    },
    {
      "seed": 210,
      "success": true,
      "steps": 47,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993550736344774,
        "lateral_m": 0.00014269651455950123,
        "tilt_rad": 0.0004600942819815367,
        "shaft_clear": true,
        "tip_socket": [
          1.960832753545338e-05,
          -0.00014134287657569563,
          -0.013993550736344774
        ]
      }
    },
    {
      "seed": 211,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993612020437193,
        "lateral_m": 0.0001213555661238945,
        "tilt_rad": 0.00039518365797917447,
        "shaft_clear": true,
        "tip_socket": [
          1.6435659929577887e-05,
          -0.00012023744222134051,
          -0.013993612020437193
        ]
      }
    },
    {
      "seed": 212,
      "success": true,
      "steps": 49,
      "failure": null,
      "geometry": {
        "depth_m": 0.013994098129940447,
        "lateral_m": 0.00014196903386382755,
        "tilt_rad": 0.0004501027514648155,
        "shaft_clear": true,
        "tip_socket": [
          2.1172697094931133e-05,
          -0.00014038135016431104,
          -0.013994098129940447
        ]
      }
    },
    {
      "seed": 213,
      "success": true,
      "steps": 48,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993741554118934,
        "lateral_m": 0.0001424835626922834,
        "tilt_rad": 0.00045639608390416045,
        "shaft_clear": true,
        "tip_socket": [
          2.036321124811955e-05,
          -0.0001410209391017884,
          -0.013993741554118934
        ]
      }
    },
    {
      "seed": 214,
      "success": true,
      "steps": 53,
      "failure": null,
      "geometry": {
        "depth_m": 0.01399381518398578,
        "lateral_m": 0.00014237925885183096,
        "tilt_rad": 0.0004550278555538071,
        "shaft_clear": true,
        "tip_socket": [
          2.0577823659671852e-05,
          -0.00014088437289006944,
          -0.01399381518398578
        ]
      }
    },
    {
      "seed": 215,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993981122153065,
        "lateral_m": 0.00014199503524506578,
        "tilt_rad": 0.00045164939076636066,
        "shaft_clear": true,
        "tip_socket": [
          2.094081857273052e-05,
          -0.00014044241578579976,
          -0.013993981122153065
        ]
      }
    },
    {
      "seed": 216,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.01399490672484198,
        "lateral_m": 0.00014064610663761816,
        "tilt_rad": 0.0004371142215499349,
        "shaft_clear": true,
        "tip_socket": [
          2.1734968580009094e-05,
          -0.0001389565344024752,
          -0.01399490672484198
        ]
      }
    },
    {
      "seed": 217,
      "success": true,
      "steps": 46,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993559128704775,
        "lateral_m": 0.00014266880242698302,
        "tilt_rad": 0.0004598629707396237,
        "shaft_clear": true,
        "tip_socket": [
          1.964629314311857e-05,
          -0.00014130962582812316,
          -0.013993559128704775
        ]
      }
    },
    {
      "seed": 218,
      "success": true,
      "steps": 45,
      "failure": null,
      "geometry": {
        "depth_m": 0.013993678031570436,
        "lateral_m": 0.0001423753083413609,
        "tilt_rad": 0.000457032217147313,
        "shaft_clear": true,
        "tip_socket": [
          2.0117749731788954e-05,
          -0.00014094681468918233,
          -0.013993678031570436
        ]
      }
    },
    {
      "seed": 219,
      "success": true,
      "steps": 42,
      "failure": null,
      "geometry": {
        "depth_m": 0.01399294249600462,
        "lateral_m": 0.00017109834440982372,
        "tilt_rad": 0.0005412127970682249,
        "shaft_clear": true,
        "tip_socket": [
          2.4844337410270738e-05,
          -0.00016928497381169801,
          -0.01399294249600462
        ]
      }
    }
  ],
  "timeout_truncated": true,
  "timeout_bootstrap_mask": 1,
  "wall_collision_peak_n": 3.838396160254587,
  "wall_collision_success": false,
  "action_dim": 12,
  "state_dim": 105,
  "physics_hz": 500,
  "policy_hz": 20
}
```

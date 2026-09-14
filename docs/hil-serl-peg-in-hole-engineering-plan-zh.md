# Peg-in-hole 工程复现与两周前置计划

本文把当前仓库改造成一个可落地的 peg-in-hole 学习和部署流程。目标是：机器人到位前在带 NVIDIA H20 的服务器上走通软件、数据、仿真和分布式训练；机器人到位后先完成低风险的接口和标定验收，再逐级放开真实插入。计划依据 [HIL-SERL 论文](https://arxiv.org/abs/2410.21845)、[官方仓库](https://github.com/rail-berkeley/hil-serl) 以及本仓库已有的 [Mock 指南](stage2-mock-guide.md)、[MuJoCo 仿真指南](stage3-simulation-guide.md) 和阶段报告。

## 1. 交付目标和前提

### 首个可交付版本

固定一种 peg、孔和夹具，单臂完成：

```text
reset -> 抓取/保持 -> 视觉对准 -> 接触探测 -> 插入 -> 成功确认 -> 退出
```

首版不把多型号泛化、双臂协同、触觉、动态障碍和高速节拍作为交付条件。成功必须由任务指标定义，而不是只看分类器：

- 插入深度达到经过工装标定的值；
- XY 偏差和姿态误差在容差内，或连接器/锁止信号成立；
- 峰值力、力矩和接触持续时间没有超过现场限值；
- 没有触发工作空间、看门狗、控制器 fault 或急停。

对于线束插接主场景，建议把工装分成两个可验收阶段：第一阶段使用带定位基准的刚性 peg/插座，先验证视觉对准、接触和插入控制；第二阶段替换为真实连接器和线缆，增加夹持姿态、线缆弯曲半径、应变释放和锁止/电气连续性指标。当前 MuJoCo XML 只描述刚性 peg 和孔，没有线缆柔性、连接器锁止或电气信号，因此只能覆盖第一阶段的软件闭环。

### 需要尽快确认的硬件事实

H20 是训练服务器的 GPU；它不能替代机器人现场的控制器、实时网络、相机和力传感器。机器人型号目前没有在任务描述中给出，因此计划把机器人相关部分做成适配层，并设置一个决策点：

| 情况 | 实施方式 |
| --- | --- |
| 目标是 Franka，已有 ROS/FCI | 复用 `serl_robot_infra/franka_env` 和 Flask/ROS server，重新填写位姿、相机、力控和安全参数 |
| 目标不是 Franka，或没有兼容 ROS 控制器 | 新写 `NubelaXRobotEnv`/现场 adapter，保持 Gymnasium 的观测、动作和错误语义，不强行调用 Franka API |
| 没有六维力传感器 | 先做低速位置/阻抗方案；把接触检测限制为可用的电流、控制器估计力或几何信号，并降低成功承诺 |

在机器人型号、末端工具、夹爪、相机、控制接口和力传感器确认前，不应写死 `SERVER_URL`、相机序列号、TCP 位姿或 impedance 参数。

## 2. 目标系统架构

```text
H20 服务器
  Learner: train_rlpd.py --learner
  数据盘: demo / classifier / online buffer / checkpoint / manifest
  Agentlace: request 5588, broadcast 5589
        <受限的实验网>
机器人现场
  Actor: train_rlpd.py --actor
  Gym adapter + 相机 + 末端状态/力 + 遥操作
  本地 safety supervisor + watchdog + estop
  控制器/机器人/夹爪
```

参数同步和训练可以跨机器，但动作限位、力限位、急停、通信超时和机器人停止必须在现场本地执行。H20 断电或网络断开时，机器人不能继续按旧动作运动。

环境契约冻结为：

| 项目 | 首版约定 |
| --- | --- |
| action | `float32[6]`，`delta_xyz + delta_rotvec`，范围 `[-1, 1]`；夹爪固定关闭时使用 `GripperCloseEnv` |
| action frame | 明确是 base 或 tool；代码和日志必须写出，不用“默认坐标系” |
| state | `tcp_pose(6) + tcp_vel(6) + tcp_force(3) + tcp_torque(3) + gripper(1)`，共 19 维；姿态观测为 xyz Euler 时要记录转换 |
| image | 每路 `uint8[1,128,128,3]`，明确 BGR/RGB、裁剪、曝光和时间戳 |
| step | 固定控制频率，保存 proposed、executed、intervention 三种动作和控制器回执 |
| episode | `terminated` 表示成功/故障，`truncated` 表示时间上限；保存原因字符串 |
| 安全 | 现场 workspace、速度/加速度、力/力矩、命令 deadline、看门狗和 estop 参数全部版本化 |

## 3. 现在就可以做的工作

### 3.1 固定环境和版本

当前工作区有未提交的仿真和诊断改动。先保存当前 commit、`git diff`、Python 包版本和 GPU 状态，单独建立实验目录；不要用新产物覆盖已有 `docs/reports`。

在 H20 服务器上按仓库约定使用 Python 3.10：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda create -n hilserl python=3.10 pip -y
conda activate hilserl

# 先按 CUDA 驱动选择 JAX；示例是仓库 README 的 CUDA 12 安装方式
python -m pip install --upgrade "jax[cuda12_pip]==0.4.35" \
  -f https://storage.googleapis.com/jax-releases/jax_cuda_releases.html

python -m pip install -e ./serl_launcher
python -m pip install -r ./serl_launcher/requirements.txt
python -m pip install -e ./serl_robot_infra
python -m pip install -r ./environment/requirements-sim.txt
python -m pip check
```

若服务器已有验收环境，优先使用 `environment/requirements-server.lock.txt` 和 `environment/constraints-server.txt` 重建，不要把系统 Python 3.12 或其它环境的 JAX/Flax 混进来。检查：

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_CPP_MIN_LOG_LEVEL=2
export MPLBACKEND=Agg
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1

nvidia-smi
python - <<'PY'
import jax
print(jax.devices())
assert any(d.platform == "gpu" for d in jax.devices())
PY
python -m compileall serl_launcher serl_robot_infra examples scripts
```

TensorFlow 在需要时可隐藏 GPU，避免与 JAX 抢显存；不要把 H20 训练卡配置成 JAX 默认整卡预分配。

### 3.2 先通过无机器人验收

仓库已有分阶段验收入口：

```bash
python scripts/verify_stage1.py --require-gpu \
  --report /tmp/hilserl-stage1-h20.json

python -m unittest discover -s tests -p 'test_stage2.py' -v
python -m unittest discover -s tests -p 'test_stage3.py' -v

# Mock 协议、Actor/Learner、故障注入和落盘检查
bash scripts/reproduce_stage2.sh
```

Mock 只能验证 HTTP 协议、session/seq、超时、暂停、数据分流和 Agentlace；它没有接触物理，不能用来调插入力。

### 3.3 跑通 MuJoCo peg-in-hole

当前模型在 `serl_robot_infra/nubelax/assets/peg_in_hole.xml`，环境在 `serl_robot_infra/nubelax/sim_env.py`，配置在 `examples/experiments/nubelax_sim/config.py`。推荐先使用 OSMesa，避免无头服务器长时间 EGL 像素回读崩溃：

```bash
sudo apt-get install -y libosmesa6
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=disabled

RUN="$PWD/docs/reports/stage3/runs/peg-plan-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/stage3_pipeline.py collect --run-dir "$RUN" --episodes 360
python scripts/stage3_pipeline.py bc --run-dir "$RUN" --bc-steps 1000
python scripts/stage3_pipeline.py classifier --run-dir "$RUN" --classifier-steps 500
```

也可以运行总验收：

```bash
python scripts/verify_stage3.py --report-dir docs/reports/stage3/peg-plan-review
```

阶段三的专家数据由 `scripted_action` 产生，是“有特权状态”的合成示范，不是开源真实数据，也不是视觉策略。当前报告中已有 BC 仿真结果：state 标准化、较长训练和动作 guard 后，开发 seed 达到 20/20，独立 holdout 也达到 20/20；原始无 guard checkpoint 在开发/holdout 为 18/20 和 17/20。这个结果只能作为软件基线，不能直接作为真机成功率。

### 3.4 开源数据/仿真数据的可执行策略

本仓库没有官方 peg-in-hole 真实 demonstration 数据集，不能假设下载一个通用机器人数据集后就能训练出当前任务。当前最可控的离线数据路线是：

1. 用 MuJoCo 的 `scripted_action` 生成成功、半插入、错位、超力和时间上限轨迹。
2. 用独立 seed 划分 train/validation/holdout，按 episode 划分，保存 `dataset.json`、`episode_*.npz`、`episode_*.jsonl` 和模型 XML。
3. 用 `replay_from` 转成 HIL-SERL 的 replay 结构，训练 BC 和 classifier。
4. 用独立 seed 做闭环，而不是只看 open-loop MSE。
5. 把这些数据用于验证解析、回放、分类器和 checkpoint 恢复；真机示范到位后重新训练，不能把仿真标签当成真机标签。

如果要接入其它开源机器人数据，只把它作为图像/数据加载器的接口测试或预训练研究；必须重新定义 peg、孔几何、坐标系、动作单位和成功标签后再进入任务 replay。

## 4. 两周执行计划（机器人到位前）

每一天结束都要留下命令、commit、环境变量、seed、产物路径和结果摘要。表中的“通过”是进入下一阶段的门槛。

| 时间 | 工作 | 产物和通过条件 |
| --- | --- | --- |
| 第 1 天 | H20 驱动、CUDA/JAX、锁定 Python 3.10；运行 GPU 和 compile/import 检查 | `stage1` 报告通过，记录 GPU 型号、驱动、JAX 版本 |
| 第 2 天 | 阅读并标注 `config -> env -> wrapper -> train_rlpd`；冻结 6 维动作、19 维 state、图像通道和终止语义 | `peg_in_hole_contract.md` 或 manifest 草案，所有 shape/unit 有测试 |
| 第 3 天 | 启动 Mock，验证 reset/step/pause/estop/session/seq/deadline；注入延迟、503、force fault | `test_stage2` 和 `reproduce_stage2.sh` 通过；故障时 Actor 停止而非重试动作 |
| 第 4 天 | 检查 MuJoCo XML、渲染后端、接触法向、孔隙/摩擦/初始位姿随机化 | 100 个 rollout 无 NaN；至少有成功、卡住、超力和 time-limit 四类终止 |
| 第 5 天 | 生成 360 段 scripted expert 数据，保存轨迹和视频预览 | train/validation/holdout episode 不重叠；成功和失败数量达到 pipeline 断言 |
| 第 6 天 | 运行 BC；检查动作尺度、rotvec、state 标准化、checkpoint round-trip | validation MSE 下降只是必要条件；所有 checkpoint 可恢复 |
| 第 7 天 | 独立 seed 做 BC 闭环评估；扫描 5k/10k/20k/30k checkpoint | 选 checkpoint 的主指标是闭环成功率；记录 force、深度、终止原因 |
| 第 8 天 | 训练图像 reward classifier，增加近成功负样本和遮挡/光照增强 | episode 级验证集；报告 precision、recall、混淆矩阵，误报不能触发“插入完成” |
| 第 9 天 | 跑 `nubelax_mock` 的真实 Actor/Learner 两进程；检查 50/50 replay、参数广播和纠正分流 | 至少一次断线/重启演练；在线和 demo buffer 数量、最后 ID 与日志一致 |
| 第 10 天 | 对照原始 HIL-SERL 默认 RLPD 训练；确认 BC 是否只作基线 | 明确记录“RLPD 从随机 SAC + demo buffer 开始”或提交并测试 BC-to-SAC 权重迁移；不混用两个 checkpoint 语义 |
| 第 11 天 | 设计真机 adapter 和 safety supervisor；定义 HTTP/ROS 或厂商 API 的错误码、deadline、watchdog | adapter 可以用 Mock 替身运行；每个动作都有 proposed/executed/ack 时间戳 |
| 第 12 天 | 准备工装和标定清单：TCP、手眼、相机内参、力零点、夹爪、孔中心和深度基准 | 标定结果有版本号和静态验证照片/数据；不把示例 RAM 位姿直接复制 |
| 第 13 天 | 完整 rehearsal：从空目录安装、生成数据、训练、评估、恢复、打包 | 新目录可重复；产物有 manifest 和 SHA-256，命令不依赖隐含 cwd |
| 第 14 天 | 代码冻结、风险复核、现场 runbook 和回滚包 | 形成 release commit、依赖锁、checkpoint、配置、急停步骤和负责人清单 |

第 5～8 天可以并行使用 H20，若显存不足就减少 batch/并行进程；不要同时启动多个默认会整卡预分配的 JAX 进程。

## 5. 机器人到位后的分级上线

### Level 0：只读和安全确认

机器人不上电运动时，先验证状态读取、相机帧、力零点、夹爪状态、时间戳、控制器模式和急停回路。校验每个单位和坐标系；相机图像保存一帧，检查 BGR/RGB 与仿真/训练输入一致。

### Level 1：手动低速运动

禁用策略动作，只用人工遥操作在空载、空工装区域测试正负 XYZ 和 rotvec 方向。限制速度、位移、姿态和力矩；确认 `executed_action` 与实际位姿变化一致。任何方向错误都在此阶段修复。

### Level 2：人工插入和脚本插入

先由人完成至少 20 次成功插入，采集成功/失败/近成功图像和完整力曲线。再用保守的 scripted controller 在固定初始位姿做低速插入，验证 reset、夹爪、孔中心、深度和力限位。只有脚本在安全限值内稳定成功，才接入策略。

### Level 3：BC shadow 和人工随时接管

策略只输出动作并记录，现场 supervisor 可以一键阻断；先在不接触孔的对准区域运行，检查动作方向、延迟和分布。随后允许接触，但把策略动作限幅设置为人工确认的值，接管动作必须覆盖策略动作并写入 intervention buffer。

### Level 4：HIL-SERL 在线学习

Learner 在 H20 运行，Actor 在现场运行。第一轮只学习单一工装和小随机范围；按 episode 检查成功、失败、接管次数、峰值力、通信延迟和策略版本。任何通信异常都让现场 supervisor pause/estop，恢复必须显式 reset。

## 6. 真机适配的实现清单

建议新增一个与 `NubelaXRobotEnv` 同契约的现场环境，而不是在训练脚本中散落硬件判断：

```text
现场 adapter
  - connect / reset / step / pause / close
  - get observation: state + synchronized images
  - command: delta_xyz + delta_rotvec (+ fixed gripper)
  - local clip: workspace, speed, force, deadline
  - return executed_action and termination_reason
  - append episode JSONL and flush
```

必须实现并测试：

- HTTP/ROS/厂商调用有连接和读取超时；动作超时后不自动重试，因为动作可能已经执行。
- session/sequence/deadline 或等价的单调命令号，防止旧动作在 reset 后继续执行。
- 现场 watchdog 在 Actor 或 H20 断开时停止运动。
- pause、clear fault、estop 的状态机和权限；reset 前不能默默清除急停。
- 发送动作前和控制器实际执行后都记录动作；训练标签选哪一个必须固定。
- 相机帧与状态按时间戳配对；丢帧、冻结、曝光变化和分辨率异常进入 fault。
- 力/力矩先做零点、工具重力和坐标系校准；成功分类器不能单独覆盖 force limit。
- `fake_env/spec_only` 路径不导入 `pynput`、相机 SDK、ROS 或网络请求，以便 Learner 在 H20 无硬件启动。

## 7. 数据、目录和恢复规范

每个 run 使用独立目录，避免依赖当前工作目录：

```text
runs/<task>/<run_id>/
  config.json              # git commit、环境变量、设备、动作/状态契约
  dataset_manifest.json    # episode、seed、split、标定版本
  classifier_data/*.pkl
  classifier_ckpt/
  demo_data/*.pkl
  checkpoint/              # SAC/BC Flax checkpoint
  buffer/*.pkl
  demo_buffer/*.pkl
  episodes/<episode_id>.jsonl
  videos/
  metrics.json
  files.sha256
```

`episode.jsonl` 至少记录：`episode_id`、UTC/单调时间、seed、policy version、proposed/executed/intervention action、state、图像时间戳、reward/logit、插入深度、峰值力/力矩、终止原因、标定 ID 和控制器参数。训练 pkl 可以只保留 replay 所需字段，大型视频和诊断元数据走旁路日志。

断点恢复要同时验证三件事：

1. Flax agent checkpoint 能恢复同样的网络结构和 step；
2. online/demo buffer 的最后 ID 和 transition 数连续；
3. Actor 已收到的参数版本与 Learner checkpoint 一致或有明确滞后值。

Checkpoint 目录存在但为空、pkl 最后一块损坏、Actor 上传未确认、Learner 重启后重复插入，均应有失败测试和清理策略。

## 8. 验收指标

### 软件和仿真

- `compileall`、阶段单元测试、Mock 两进程验收全部通过。
- MuJoCo 至少 3 个随机 seed 组，每组 20 个独立 holdout episode；报告闭环成功率、深度、峰值力和终止原因。
- classifier 按 episode 划分验证集，报告 precision/recall；近成功负样本的误报率是重点。
- checkpoint 和 replay round-trip 逐叶一致；文件有 SHA-256。
- BC/RLPD 训练指标不出现 NaN；H20 显存和训练吞吐被记录。

### 真机分阶段门槛

数值要按工装能力最终批准，以下是默认的工程门槛：

| 阶段 | 建议门槛 |
| --- | --- |
| 人工/脚本 | 20 次连续试验无超力/急停；成功定义全部满足 |
| BC shadow | 20 次不接触对准动作方向正确，零次越过安全盒 |
| HIL 初始 | 先允许人工全程接管；连续 10 个 episode 无通信/状态错误 |
| 策略评估 | 至少 50 个独立 episode，成功率、峰值力、接管率和最坏情况同时报告；发布门槛由业务和安全负责人批准 |

不要用单次成功、训练 loss 或分类器训练准确率替代这些指标。

## 9. 设计自检和优化后的结论

在执行计划后做一次反向检查，发现以下不足并已在上文修正：

1. **把仿真成功当成真机成功**：已将 MuJoCo 结果标为软件基线，并增加人工/脚本/BC/HIL 分级门槛。当前仿真示范力峰值可能为 0，不能证明力反馈已经学会。
2. **假设存在可直接下载的 peg-in-hole 开源数据**：仓库没有这样的官方数据；计划改为可审计的 scripted expert 数据，同时明确真机示范必须重采集。
3. **直接把 BC checkpoint 接到 SAC**：当前代码没有兼容的自动迁移；计划默认 BC 作为基线，RLPD 先使用 demo buffer。若要迁移，必须单独实现参数映射和闭环对照。
4. **忽略真实机器人型号差异**：`FrankaEnv` 只适合 Franka/兼容控制器；已设置 adapter 决策点，不把 Franka endpoint 当通用接口。
5. **让 H20 负责安全**：已把 watchdog、限位、急停和超力放到机器人现场；网络只传训练和策略参数。
6. **用 open-loop MSE 选择策略**：stage3 已观察到 MSE 与闭环成功脱钩；计划以独立 seed 闭环和硬安全指标选 checkpoint。
7. **忽略动作延迟和 executed label**：契约同时保存 proposed/executed，真机先做方向、延迟和控制回执校验，再决定训练标签。
8. **忽略 cwd 和未提交产物**：计划为每次 run 生成显式目录、manifest 和 hash，并在第 14 天冻结 commit；不覆盖当前用户已有改动。

因此，优化后的最短可行路径是：先完成 H20 软件基线和 Mock，再完成 MuJoCo 接触/数据/闭环验收，随后冻结 adapter 和安全协议，机器人到位后从 Level 0 逐步升级到 HIL-SERL。任何一级未通过都停在该级修复，不跳级把仿真 checkpoint 直接用于真实插入。

## 10. 现场启动顺序（模板）

以下是接口确认后的模板，地址、端口、控制器和任务配置必须替换成现场批准值：

```bash
# H20 learner
source /opt/conda/etc/profile.d/conda.sh
conda activate hilserl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.3
export WANDB_MODE=disabled
cd runs/<task>/<run_id>
python /path/to/hil-serl/examples/train_rlpd.py \
  --exp_name=<task_config> \
  --checkpoint_path=checkpoint \
  --demo_path=demo_data/<validated_demo>.pkl \
  --trainer_port=5588 --broadcast_port=5589 \
  --learner
```

```bash
# 机器人现场 actor：先由 supervisor 允许动作，再启动
source <robot_ros_workspace>/devel/setup.bash  # 仅 ROS 方案需要
conda activate hilserl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd runs/<task>/<run_id>
python /path/to/hil-serl/examples/train_rlpd.py \
  --exp_name=<task_config> \
  --checkpoint_path=checkpoint \
  --ip=<learner_private_ip> \
  --trainer_port=5588 --broadcast_port=5589 \
  --actor
```

启动前必须确认：机器人处于正确的控制模式、末端工具和孔工装已固定、急停可用、workspace/force limit 已加载、相机帧正常、Learner/Actor 的 commit 和配置 hash 相同。启动脚本中的示例 IP、相机序列号和 RAM 位姿不能直接用于你的场景。

# HIL-SERL 方法与代码学习笔记

本文用于学习 HIL-SERL 的方法和本仓库的实现。方法原始资料是 [HIL-SERL 项目页](https://hil-serl.github.io/)、[rail-berkeley/hil-serl](https://github.com/rail-berkeley/hil-serl) 和论文 [Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning](https://arxiv.org/abs/2410.21845)。代码说明以当前工作区为准；工作区还包含 `nubelax` 的 Mock、MuJoCo 和阶段性诊断代码。

## 1. 先建立正确的心智模型

HIL-SERL 不是一个单独的网络结构，而是一套“数据、奖励、人工纠正和分布式训练”组合起来的机器人强化学习流程：

1. 人先用遥操作完成若干成功轨迹，并采集成功/失败图像。
2. 图像分类器把“任务完成”变成稀疏的二值奖励。
3. 用成功示范做行为克隆（BC），得到一个可以开始工作的策略基线。
4. 在线运行时，策略遇到错误由人接管；接管动作覆盖策略动作，同时保存到在线回放和纠正/示范回放。
5. Learner 使用 SAC 更新策略。每个 batch 一半来自在线经验，一半来自已有示范和人工纠正，这就是代码中的 RLPD 风格采样。
6. Learner 周期性把参数广播给 Actor。Actor 继续执行，形成“策略执行 -> 人纠正 -> 回放 -> 学习 -> 参数同步”的闭环。

因此，只有“训练一个 SAC 网络”不能复现 HIL-SERL。观测/动作契约、奖励标签、人工接管、回放边界、Actor/Learner 通信和现场安全层同样是方法的一部分。

## 2. 从任务到训练的完整数据流

```mermaid
flowchart LR
    C[相机/本体/力传感器] --> E[Gymnasium 环境]
    M[SpaceMouse 或人工接管] --> W[Intervention wrapper]
    E --> O[观测: state + RGB]
    O --> P[视觉编码器 + proprio MLP + SAC policy]
    P --> A[六维笛卡尔增量动作]
    A --> W
    W --> R[真实执行动作]
    R --> T[transition]
    T --> B1[online replay]
    T --> B2[intervention/demo replay]
    B0[离线成功示范] --> B2
    B1 --> L[Learner: SAC/RLPD]
    B2 --> L
    L -->|Agentlace 参数广播| P
    S[成功/失败图像] --> RC[二分类 reward classifier]
    RC --> E
```

当前仓库中的对应入口如下：

| 阶段 | 入口 | 主要代码 |
| --- | --- | --- |
| 环境和 wrapper | 任务 `TrainConfig.get_environment` | `examples/experiments/*/config.py`、`serl_robot_infra/franka_env/envs/` |
| 成功/失败采集 | `python examples/record_success_fail.py` | `record_success_fail.py`、`franka_env` |
| 奖励分类器 | `python examples/train_reward_classifier.py` | `serl_launcher/networks/reward_classifier.py` |
| 成功示范采集 | `python examples/record_demos.py` | `record_demos.py`、`SpacemouseIntervention` |
| BC 基线 | `python examples/train_bc.py` | `serl_launcher/agents/continuous/bc.py` |
| HIL-SERL 在线训练 | `python examples/train_rlpd.py --learner/--actor` | `train_rlpd.py`、SAC agent、Agentlace |
| 回放 | - | `serl_launcher/data/memory_efficient_replay_buffer.py` |
| 视觉模型 | - | `serl_launcher/vision/resnet_v1.py`、`launcher.py` |

## 3. 观测和动作契约

### 3.1 原始 Franka 环境

`FrankaEnv` 的原始观测包含：

- `state.tcp_pose`: xyz（米）+ quaternion（xyzw），形状 `(7,)`。
- `state.tcp_vel`: 线速度和角速度，形状 `(6,)`。
- `state.tcp_force`、`state.tcp_torque`: 末端力/力矩，各 `(3,)`。
- `state.gripper_pose`: 夹爪状态，形状 `(1,)`。
- `images.<camera>`: 经过裁剪、缩放的 RGB 图像；相机采集代码内部需要核对 BGR/RGB 转换。

任务配置通常把 wrapper 按下面顺序叠加：

```text
基础环境
  -> GripperCloseEnv（固定夹爪任务将动作从 7 维变为 6 维）
  -> SpacemouseIntervention（真机才创建遥操作设备）
  -> RelativeFrame（工具坐标动作转基坐标）
  -> Quat2EulerWrapper（姿态从 quaternion 变为 xyz Euler）
  -> SERLObsWrapper（挑选 proprio 并展平 state）
  -> ChunkingWrapper（默认 obs_horizon=1）
  -> MultiCameraBinaryRewardClassifierWrapper（只在 Actor/采集时启用）
```

`SERLObsWrapper` 后，策略拿到的典型数据是 `state: (1, 19)` 和每路图像 `(1, 128, 128, 3)`；外层 batch 维度由 replay iterator 增加。这里的 19 维是 `tcp_pose(6) + tcp_vel(6) + tcp_force(3) + tcp_torque(3) + gripper_pose(1)`，不能在新任务中靠固定索引猜插入深度。

### 3.2 动作的物理含义

策略输出在 `[-1, 1]` 内：固定夹爪单臂一般是六维 `delta_xyz + delta_rotvec`。`FrankaEnv.step` 先按 `ACTION_SCALE` 缩放平移和旋转，再用 `Rotation.from_rotvec` 左乘当前姿态。旋转动作是旋转向量增量，不是把 Euler 角逐分量相加。

真实部署前必须冻结以下字段并写入日志：

| 字段 | 必须明确 |
| --- | --- |
| 坐标系 | base、tool、camera 的定义和变换方向 |
| 单位 | 米/毫米、弧度/度、N/Nm |
| 频率 | 相机、状态、控制命令和实际执行频率 |
| 动作尺度 | 每一步最大平移、旋转和夹爪增量 |
| 实际动作 | 发送给控制器的动作是否被裁剪、延迟或限速 |
| 终止 | 成功、碰撞/超力、急停、通信故障、时间上限分别是什么 |

### 3.3 仿真环境的契约

`serl_robot_infra/nubelax/sim_env.py` 提供了当前 peg-in-hole 软件验证入口：

- six-dimensional base-frame action，平移尺度为 `0.002 m/step`，旋转尺度为 `0.02 rad/step`。
- `state` 为 19 维，图像为两路 128x128 BGR 图像。
- MuJoCo 模型由圆柱 peg 和 16 个 box 近似圆孔组成。
- reset 会随机化孔隙、摩擦、动作延迟和初始位姿。
- success 由插入深度、XY 误差、姿态误差和超力约束共同定义。

这是接触物理的笛卡尔 mocap 环境，不包含目标机器人关节动力学、真实传感器噪声、控制器内环和工具柔顺性。它适合验证数据管线和算法闭环，不能单独证明真机成功。

## 4. 奖励分类器为什么需要单独训练

插入任务的成功通常是“插到底并保持姿态/锁止”，只用 TCP 到目标点的几何距离容易把接触卡住、半插入或错误姿态当成成功。因此 HIL-SERL 使用相机图像训练二分类器：

```text
classifier_data/*success*.pkl -> label 1
classifier_data/*failure*.pkl -> label 0
train_reward_classifier.py -> classifier_ckpt/
Actor observation -> sigmoid(logit) > threshold -> reward=1
```

`record_success_fail.py` 通过人工标记成功帧和收集其它失败帧。训练代码对正负样本各取一半，并使用随机裁剪增强。对于新 peg-in-hole，应把以下帧都放进负集：未接近、碰撞卡住、部分插入、插入后被抬出、遮挡和不同光照。验证集必须按 episode 划分，不能把同一条轨迹的相邻帧同时放进训练和验证。

分类器只负责学习奖励信号，不替代硬安全条件。真机奖励应是：

```text
reward = classifier_success
         AND insertion_depth_sensor_or_geometry
         AND force_within_limit
         AND no_estop_or_fault
```

工程上建议记录分类器 logit、阈值、硬指标和最终成功原因，这样可以区分“视觉误报”与“控制没有插入”。

## 5. 示范、人工干预和 transition

### 5.1 示范采集

`record_demos.py` 中，策略动作先设为零，`SpacemouseIntervention` 接管后把 `info["intervene_action"]` 写回 transition。每条记录至少包含：

```text
observations, actions, next_observations,
rewards, masks, dones
```

Learner 启动时通过 `--demo_path` 预加载这些 pkl；BC 训练则从当前工作目录的 `demo_data/*.pkl` 加载。

### 5.2 在线接管

`train_rlpd.py` 的 Actor 每一步先让策略输出动作，然后调用环境。若 `info` 中存在 `intervene_action`，就用实际接管动作覆盖策略动作；如果有 `executed_action`，则继续用控制器实际执行的动作作为训练标签。该 transition 同时进入：

1. 在线 replay，保持环境轨迹；
2. intervention/demo replay，作为高价值纠正数据。

代码将 intervention transition 的 `dones` 设为 `True`，使抽取到的纠正片段不会错误地跨越到下一段轨迹；同时应保留环境原本的 `masks` 语义。新环境实现时必须用单元测试验证 episode 边界、时间截断和纠正分流。

### 5.3 为什么人工纠正有效

普通 off-policy RL 在稀疏奖励插入任务中需要大量随机探索，而随机动作很容易碰撞、卡死或离开工作空间。人工在关键状态给出少量纠正，直接提供“从这个错误状态应该往哪里走”的局部监督。RLPD 的示范混采又防止策略在早期只看到失败在线数据。

## 6. RLPD 风格 SAC 更新

Learner 在 `train_rlpd.py::_learner_updates` 中等待在线 buffer 达到 `training_starts`，然后建立两个 iterator：

```python
replay_batch = online_iterator(batch_size=config.batch_size // 2)
demo_batch = demo_iterator(batch_size=config.batch_size // 2)
batch = concat_batches(replay_batch, demo_batch, axis=0)
agent.update(batch)
```

每次更新包含若干 critic-only 更新和一次 critic/actor/temperature 联合更新，频率由 `cta_ratio` 控制；参数达到 `steps_per_update` 周期后广播给 Actor，并按 `checkpoint_period` 保存 Flax checkpoint。视觉 SAC agent 在 `make_sac_pixel_agent` 创建：预训练 ResNet 编码图像，proprio 经过 MLP，与图像特征融合后进入 actor/critic。

这里有三个容易混淆的边界：

- BC checkpoint 和 SAC checkpoint 不是同一状态结构，当前代码没有自动把 BC 权重迁移到 SAC；BC 是独立基线。若要用 BC 初始化 SAC，必须明确实现并验证参数迁移，不能只把目录名改成相同。
- `demo_buffer` 需要在 Learner 启动前非空；只有离线数据而没有 Actor 时，原始 RLPD 入口仍会等待在线 buffer。
- `MemoryEfficientReplayBuffer` 为节省图像存储，会利用相邻帧重建 `next_observations`。episode 边界会额外占槽位，所以 `len(buffer)` 不是业务 transition 数。

## 7. Actor/Learner 工程流程

### Learner

1. 根据 `exp_name` 创建 `TrainConfig` 和 `fake_env=True` 的 observation/action spec。
2. 创建 SAC pixel agent，并恢复 checkpoint（如果存在）。
3. 创建 online replay 和 demo replay，读取 `--demo_path` 与 checkpoint 下的 buffer。
4. 启动 `TrainerServer`，注册 `actor_env` 和 `actor_env_intvn`。
5. 等待 Actor 上传在线 transition，发布初始网络。
6. 50/50 抽取在线/示范 batch，更新 SAC，周期性发布参数和保存 checkpoint。

### Actor

1. 创建真实环境、相机和遥操作设备；本仓库使用 `fake_env=False`。
2. 等待 Learner，通过 `TrainerClient` 注册两个 data store。
3. 接收参数，循环 reset、策略推理、人工接管、执行和记录 transition。
4. episode 结束时发送统计，并确认最近的数据已经被 Learner 接收。
5. 定期把 buffer 分块落盘，退出前 flush；通信故障时暂停环境并退出，不能无条件重试一个可能已经执行过的动作。

默认通信端口是 request `5588`、broadcast `5589`。H20 服务器可以运行 Learner，Actor 和机器人控制器应尽量放在机器人现场网络；安全停机、超力和动作限位必须在现场本地生效，不能依赖 H20 或网络往返。

## 8. 读代码的建议顺序

按下面顺序阅读能最快建立因果关系：

1. `examples/experiments/ram_insertion/config.py`：看任务如何选择环境、wrapper、图像键和训练参数。
2. `serl_robot_infra/franka_env/envs/franka_env.py`：看动作如何变成 HTTP 控制命令、观测如何从相机/状态拼出。
3. `serl_robot_infra/franka_env/envs/wrappers.py`：重点看 `SpacemouseIntervention`、`RelativeFrame`、`Quat2EulerWrapper` 和奖励 wrapper。
4. `examples/record_demos.py` 和 `examples/train_reward_classifier.py`：看数据文件格式及奖励标签。
5. `examples/train_bc.py`：理解视觉 BC 的 replay 采样、checkpoint 和评估。
6. `examples/train_rlpd.py`：先读 `_actor`，再读 `_learner_updates`，最后读 `main` 的 buffer/agent 构造。
7. `serl_launcher/serl_launcher/agents/continuous/sac.py`、`bc.py`：看 update 和 action distribution。
8. `serl_launcher/serl_launcher/data/memory_efficient_replay_buffer.py`：核对图像堆叠和 episode 边界。
9. `serl_robot_infra/nubelax/sim_env.py`、`examples/experiments/nubelax_sim/config.py`：看当前 peg-in-hole 仿真如何复用契约。

## 9. 当前实现的学习要点与陷阱

| 现象 | 正确理解 |
| --- | --- |
| `fake_env=True` | 只应提供 spec；不能访问机器人、相机或键盘。当前 NubelaX spec-only 路径已按此设计，旧 Franka 任务需谨慎检查。 |
| `done` 和 `truncated` | 成功/故障是 terminated；时间上限是 truncated。bootstrap mask 通常应对时间截断保留，对真正终止关闭。 |
| `state[0, 6]` | 这是某一任务的硬编码，不应复制到新插孔任务。用命名字段或显式 index map。 |
| 图像颜色 | RealSense 读取、OpenCV、MuJoCo render 和 encoder 的颜色通道必须固定并记录。 |
| 旋转 | 动作是 rotvec 增量，观测可能转成 Euler；两者不是同一种数值语义。 |
| `random_steps=0` | 只是不走均匀随机动作分支，不表示初始策略已经安全。 |
| 训练指标 | BC RMSE 不能代替闭环成功率；必须用独立 reset seed 做完整 rollout。当前 stage3 已观察到 RMSE 和闭环成功脱钩。 |
| 力反馈 | 当前 MuJoCo 专家示范的峰值力为 0，不能据此声称策略学会了插入力控。 |
| 文件路径 | `classifier_data/`、`demo_data/` 和 `classifier_ckpt/` 默认相对进程当前工作目录；实验应为每个 run 固定工作目录。 |

## 10. 学习检查题

完成阅读后，应能回答：

1. 为什么插入任务需要视觉分类器，而不是只用 TCP 几何距离？
2. 人工接管的动作为什么同时进入 online replay 和 intervention/demo replay？
3. 为什么 intervention transition 的 `dones` 要特别处理？
4. Actor 与 Learner 为什么分开，网络断开时哪个组件负责让机器人停止？
5. `RelativeFrame`、`Quat2EulerWrapper` 和 `GripperCloseEnv` 改变了哪一层契约？
6. 为什么 BC 的验证 MSE 下降不等于真机成功率提高？
7. MuJoCo 插孔模型验证了什么，又没有验证什么？

如果这些问题都能用代码位置和数据字段回答，就已经掌握了 HIL-SERL 的主要工作方式；下一步应阅读工程计划文档，按阶段跑通 Mock 和 MuJoCo。

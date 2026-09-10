# 第 1～2 天：HIL-SERL 接口基线

基于仓库提交 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`。本文记录现有实现及第 3～5 天需处理的接口问题，不代表机器人或仿真已连接。

## 1. 模块与执行位置

| 模块 | 当前入口 | 职责 |
| --- | --- | --- |
| 学习器 | `examples/train_rlpd.py --learner` | 从在线/示范 buffer 各采样一半，更新 SAC，发布参数 |
| 执行器 | 同一脚本 `--actor` | 读取观测、推理、执行或接管、发送 transition |
| BC | `examples/train_bc.py` | 独立模仿学习训练与评估 |
| 成功分类器 | `examples/train_reward_classifier.py` | 二分类稀疏奖励 |
| 采集 | `record_success_fail.py`、`record_demos.py` | 分类器正负样本、成功示范 |
| 硬件环境 | `serl_robot_infra/franka_env/envs/franka_env.py` | HTTP 请求、相机、reset、动作执行 |
| 配置 | `examples/experiments/config.py`、各任务 `config.py` | 动作/观测、wrapper、训练超参数 |

SSH 服务器负责 learner、数据处理和软件验证。机器人现场未来运行 actor、设备驱动和遥操作；控制器闭环留在现场。当前不需要 X11 转发或远程桌面。

## 2. Observation 与动作

`FrankaEnv` 原始 observation：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `state.tcp_pose` | `(7,)` | xyz（米）与四元数 xyzw |
| `state.tcp_vel` | `(6,)` | 末端线/角速度；接入新设备时核对单位及参考系 |
| `state.tcp_force` / `tcp_torque` | 各 `(3,)` | 力/力矩，需核对零点、参考系与工具补偿 |
| `state.gripper_pose` | `(1,)` | 归一化夹爪状态 |
| `images.<camera>` | `(128,128,3)`，uint8 | 裁剪/缩放后的颜色图像 |

当前 `RSCapture` 默认 `depth=False`，因此 RGB-D 相机不等于策略已使用深度。彩色采集为 BGR8；新数据源必须与已有编码器输入处理保持一致，不能静默改变颜色通道。深度与高频力数据先作为原始日志的独立流规划，不直接塞入已有图像编码器。

以 RAM 配置为参考，wrapper 顺序为 `GripperCloseEnv -> SpacemouseIntervention（仅真实端）-> RelativeFrame -> Quat2EulerWrapper -> SERLObsWrapper -> ChunkingWrapper -> reward wrapper`。固定夹爪策略动作是 `(6,)`；基础环境动作是 `(7,)`，范围均为 `[-1,1]`。`GripperCloseEnv` 补入零夹爪命令，并不保证硬件自动夹紧。

**旋转动作是 rotation vector 增量，不是直接相加的 Euler 角。** `FrankaEnv.step` 使用 `Rotation.from_rotvec`，再左乘当前姿态。`RelativeFrame` 将工具坐标系动作转到基坐标系。计划中的 `delta_rpy` 必须据此细化为 `delta_rotvec`，并对遥操作动作执行相同变换。位置和旋转各乘 `ACTION_SCALE`，禁止直接照抄 RAM 的步长和工作空间到新工装。

`Quat2EulerWrapper` 将观测中的姿态改成 6 维；选择全部五类 proprio 字段时共 19 维。`SERLObsWrapper` 将 state 展平、相机提升到顶层；Gymnasium Dict 的键顺序决定展开顺序，不能假定等于传入列表。`obs_horizon=1` 时，策略输入为 `state: (1,19)`、每相机 `(1,128,128,3)`；训练再增加 batch 维。不要复用示例里 `state[0,6]` 的硬编码索引来判断新任务插入深度。

## 3. Reset、终止和数据

`reset()` 返回 `(obs, info)`；`step()` 返回 `(next_obs, reward, terminated, truncated, info)`。当前 Franka 将成功、长度上限和 Esc 合并为 `done`，`truncated=False`；新环境需区分成功/故障终止与时间截断，并同步调整采集、评估及 replay mask。当前若只复制 Gymnasium 时间截断语义，部分 `while not done` 循环会忽略截断。

现有 transition 必需字段：

```text
observations, actions, next_observations, rewards, masks, dones
masks = 1.0 - done  # 当前实现，后续统一时间截断语义
```

`info['intervene_action']` 存在时，actor 用实际接管动作覆盖策略动作；transition 进入在线 buffer，同时进入接管/demo buffer。成功示范预先加载 demo buffer；训练 batch 在线/示范各占 50%。`MemoryEfficientReplayBuffer` 用相邻帧重建 next image，episode 边界多占槽位，因此 `len(buffer)` 不等于业务 transition 数。`pack_obs_and_next_obs=True` 的双帧图像必须在 agent 更新时解包。

已有训练数组不保留完整审计元数据。第 3～5 天定义旁路 episode manifest：`episode_id`、时间戳、策略版本、实际动作与建议动作、相机标定、控制参数、接管/终止原因、视频路径；不要把视频和大字典复制到每个训练 batch。

## 4. 通信、训练和 checkpoint

`make_trainer_config()` 默认 request 端口 5588、参数广播端口 5589，请求类型 `send-stats`。注册数据源为 `actor_env` 和 `actor_env_intvn`；actor 用 `TrainerClient` 上传，learner 用 `TrainerServer` 接收，`recv_network_callback` 更新参数。库支持通信接口不等于已验证断线恢复；本阶段只检查接口导入与配置，第 3～5 天再做双进程传输和故障注入。

默认 `batch_size=256`、`training_starts=100`、`steps_per_update=50`、`random_steps=0`。注意 `random_steps=0` 仅表示不使用随机均匀动作分支，初始 SAC 仍非成熟安全策略。learner 等在线 buffer 达到阈值才更新，纯离线启动会等待 actor。

BC 与 SAC 的策略层尺寸和输出分布不同，不能直接互相恢复 checkpoint；当前将 BC 作为独立基线，SAC 通过示范/接管数据学习。Flax checkpoint 保存 agent state；示范/在线 buffer 另存 pkl，恢复时还需同一任务配置、图像键、动作维度、编码器权重和数据版本。

数据文件默认相对 **进程当前工作目录** 搜索：`classifier_data/`、`classifier_ckpt/`、`demo_data/`；`--exp_name` 不自动切换目录。后续每个任务固定一个运行目录，再从那里启动 `../../train_*.py`；原有 `run_actor.sh`、`run_learner.sh` 中占位路径需替换，不能直接作为部署完成的验证命令。

## 5. 第 3～5 天待处理项

| 问题 | 证据 | 处理与验收方向 |
| --- | --- | --- |
| `fake_env=True` 仍先访问 `/getstate` | `FrankaEnv.__init__` | 独立 spec/mock 构建路径；构造时无网络/设备访问 |
| SSH 下配置导入牵连 `pynput` | `mappings.py` 导入 RAM wrapper，顶层导入 keyboard | 将硬件输入依赖延迟到现场初始化；不把 dummy 输入伪装成遥操作 |
| RAM 即使 fake 也启动键盘监听 | `RAMEnv.__init__` | learner/spec 路径禁止初始化监听线程 |
| HTTP 请求普遍没有 timeout | `FrankaEnv` 各请求 | 增加超时、失联状态及现场停止机制 |
| BC 空数据检查错误 | `assert demo_path is not []` | 显式检查文件数、有效 transition 数，空数据快速失败 |
| checkpoint 目录存在但无文件 | `train_rlpd.py` 用目录存在推断可恢复 | 区分空目录、新训练、完整恢复；加入异常情况验证 |
| 分类器训练只打印训练准确率 | `train_reward_classifier.py` | 按 episode 划分验证集，报告误报率和漏报率 |
| 配置/奖励/采集的先后依赖 | `record_demos.py` 默认 `classifier=True` | 先采集分类器正负片段，再分类器，再示范；或显式人工标签模式 |

本次不修改这些任务逻辑；在第 1～2 天交付审查通过后按依赖顺序处理。

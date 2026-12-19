# online 当前策略与本次接管验收

2026-10-27，回合 `right-live-online-20261027-220212`。

**当前 policy 是 `zero_hold_stub`，没有加载训练模型或 checkpoint。** `--mode online` 启用人工/策略/暂停的控制权切换、来源标签及 buffer 路由，不会启动 BC/SAC 推理或在线学习。按 `p` 后输出六维零速度 `[0, 0, 0, 0, 0, 0]`，保持交还时的当前位置，不会复现刚才的遥操轨迹，也不会自动插拔。

实现位于 [right_control.py](../../../serl_robot_infra/luoshi_env/right_control.py) 的 `RightArbiter.select()`：policy 分支直接构造零动作，20 Hz 逻辑动作按每 10 点记录 chunk 标识。当前 [入口脚本](../../../scripts/luoshi_right_hil.py) 没有 `--checkpoint` 参数。

## 本回合实际发生的切换

所有步号从 0 开始，范围含两端。由每步原始 metadata 核对，不仅依据终端每 20 步打印。

| 步号 | 状态 | 条数 | 含义 |
|---|---|---:|---|
| 0–49 | hold，epoch 0 | 50 | `s` 开始，等待输入 |
| 50–550 | human，takeover 0，epoch 1 | 501 | 移动鼠标进入人工；此前未运行 policy |
| 551–565 | policy，epoch 2 | 15 | 第 551 步的 `p` 生效，持续约 0.76 秒；全部零动作 |
| 566–743 | human，takeover 1，epoch 3 | 178 | 鼠标非零输入自动接管 |
| 744–901 | hold，epoch 4 | 158 | 第 744 步按空格，进入暂停保持 |
| 902–1142 | human，takeover 2，epoch 5 | 241 | 第 902 步按 `t`，从暂停恢复人工 |

第 270、368 步的 `t` 都被记录，但当时已经是 human，所以不改变控制权和 epoch。唯一记录到的 `p` 在第 551 步，没有被拒绝。按 `p` 的实际效果是切换来源并保持；之后一移动鼠标又自动接管。

这次验证了一次交还保持策略、之后一次自动接管，以及一次暂停后恢复人工。虽然标签有两个接管 ID，**不能描述为完成了两次「人工→策略→人工」循环**：第二段之前是 hold。当前计数逻辑是在本回合已经出现过 policy 后，每次新进入 human 都增加接管 ID。

## 数据保存与核验

本回合 1143 条完整 transition、419 条接管 transition 已通过原始记录与指定 buffer 的严格匹配，并实际重载到 `MemoryEfficientReplayBufferDataStore`，逐值检查状态、动作、前后图像及 reward/mask/done。2288 个被观测引用的原始相机文件已核对；此项不等于审计所有未被观测引用的相机帧。

- 主 `buffer`：本回合增加 1143 条，累计 1975 条。
- `intervention_buffer`：178＋241＝419 条，两段保留各自真实 next observation。
- `demo_buffer`：0；本回合为混合来源的 online，不会因为按 `y` 而转为纯人工成功 demo。
- 最初 501 条 human 不计入 intervention，因为此前未进入 policy；这些数据完整保留在主 buffer。
- 终局 `success / operator_success` 记录成功，但这是管线测试的人工标签，不是模型自主完成插拔的证明。

`task_training_eligible=false` 保留。policy 仍为占位输出；当前没有通过这个入口启动模型推理、梯度更新或自动发布新权重。正常停止、下使能、idle/stationary 和断开连接全部确认。

## 产物总目录

| 内容 | 位置 |
|---|---|
| 原始回合 | [right-live-online-20261027-220212](../../../runs/luoshi_hil/right-live-online-20261027-220212/) |
| 本次验收总目录 | [right-live-online-20261027-220212-verification](../../../runs/luoshi_hil/right-live-online-20261027-220212-verification/) |
| 按键、切换、零动作核对 | [control-timeline.json](../../../runs/luoshi_hil/right-live-online-20261027-220212-verification/control-timeline.json) |
| 原始记录与 replay 验收 | [verification.json](../../../runs/luoshi_hil/right-live-online-20261027-220212-verification/verification.json) |
| 双相机、动作和接管回放 | [pipeline.mp4](../../../runs/luoshi_hil/right-live-online-20261027-220212-verification/pipeline.mp4) |

下一阶段若要机器人自主运动，需要接入匹配当前单右臂契约的 actor 和 checkpoint：六维笛卡尔速度动作、23 维状态、两路 RGB，以及相同坐标系/速度/预处理。已有旧 FR3 或不同双臂仿真契约的权重不能直接当作本入口可用模型。随后才能检验学得策略 rollout 与人工接管，再接 learner 更新和权重交还。此轮仅完成只读验收和说明更新，没有修改控制行为或运行实机。

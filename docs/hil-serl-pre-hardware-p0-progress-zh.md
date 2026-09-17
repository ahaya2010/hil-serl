# 真机到位前 P0 工作清单与进展

本文是当前阶段的执行清单。目标是在没有真机的情况下，把 H20 服务器、代码、Mock、MuJoCo 和 HIL-SERL 训练链路验收完成。它与 [工程复现计划](hil-serl-peg-in-hole-engineering-plan-zh.md) 配套，状态以当前工作区为准。

## 当前状态

| P0 项目 | 状态 | 说明 |
| --- | --- | --- |
| 测试契约稳定 | 第一轮通过 | MuJoCo seed 测试不再要求渲染图像逐像素相同；仍要求 state、shape、dtype、图像有效性和双视角差异 |
| MuJoCo 仿真干预 | 已完成第一版 | `NUBELAX_SIM_INTERVENTION_EVERY=N` 时，仿真 Actor 每 N 步用 scripted expert 动作覆盖策略动作，并写入 `intervene_action` |
| H20 干净环境 | 已验证本机 | `hilserl` Python 3.10、GPU、MuJoCo、JAX 和 Agentlace 已用于本次 smoke；仍需在目标服务器重放锁定环境 |
| Mock Actor/Learner | 已有基础验收 | `reproduce_stage2.sh` 已覆盖通信、故障注入、数据落盘和纠正分流 |
| MuJoCo BC/classifier | 已有基础验收 | `stage3_pipeline.py` 已覆盖 scripted 数据、BC、视觉分类器和 checkpoint round-trip |
| MuJoCo 完整 HIL-SERL | 第一轮通过 | `verify_sim_hilserl.py` 已覆盖仿真 Actor、Learner、干预回放、参数广播和 checkpoint restore；还需扩大步数和做重启故障演练 |
| 真机 adapter 契约 | 下一项 | 先用 Mock 替身做 conformance test，机器人型号确定后再接真实 transport |

## 已完成的代码改动

### 1. 稳定 MuJoCo seed 测试

文件：`tests/test_stage3.py`

MuJoCo 离屏渲染在连续调用中可能出现抗锯齿或像素回读差异，因此测试不再对两次 RGB 图像做逐像素相等断言。测试仍检查：

- 相同 seed 的 `randomization` 和 `state` 完全一致；
- 两路图像 shape、dtype 和内容有效；
- 两路相机视图不是同一张图。

这避免将渲染后端差异误判为物理状态不确定。

### 2. 仿真干预注入

文件：`examples/experiments/nubelax_sim/config.py`

设置环境变量后启用：

```bash
export NUBELAX_SIM_INTERVENTION_EVERY=10
```

仿真配置会每 10 步使用 `nubelax.sim_env.scripted_action` 生成一个 oracle correction，并在 `info["intervene_action"]` 中返回实际执行动作。`train_rlpd.py` 会据此将 transition 同时放入 online buffer 和 intervention/demo buffer。

该注入只用于验证数据路径，不代表真实人工操作，也不能作为策略性能结果。

## P0-1：让基础环境和测试通过

最近一次在 `hilserl` Python 3.10 环境中使用 OSMesa 验证：全量 `tests` 共 40 项，全部通过；MuJoCo 单独测试 8 项，全部通过。

在 H20 环境中执行：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate hilserl
export PYTHONPATH="$PWD/serl_robot_infra:$PWD/serl_launcher"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=disabled
export MPLBACKEND=Agg
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

python -m compileall -q serl_launcher serl_robot_infra examples scripts tests
python -m unittest discover -s tests -v
```

通过标准：

- Python 3.10 环境可导入 `jax`、`gymnasium`、`mujoco`、`agentlace`；
- JAX 至少发现一个 GPU；
- stage2/stage3 测试全部通过；
- 不依赖 `DISPLAY`、SpaceMouse、RealSense、ROS 或机器人。

阶段三测试默认使用 OSMesa；当前服务器的 EGL 长时间像素回读可能以进程 abort 结束，EGL 失败不能当作策略或物理测试失败。

如果系统默认 Python 缺少 `gymnasium`，不要在系统环境临时安装一部分包；改用仓库锁定的 `hilserl` 环境。

## P0-2：完成 Mock 和仿真协议验收

先执行已有的 Mock 全流程：

```bash
bash scripts/reproduce_stage2.sh
```

它应验证：

- session/sequence/deadline 和 reset 边界；
- HTTP 延迟、503、force fault、pause 和 estop；
- Actor/Learner 参数同步；
- online/demo buffer 的数据分流；
- `terminated`、`truncated`、`masks` 和 `dones`；
- checkpoint、JSONL 日志和最后 ID。

然后验证 MuJoCo 物理和离线数据：

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa

RUN="$PWD/docs/reports/stage3/runs/p0-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/stage3_pipeline.py collect --run-dir "$RUN" --episodes 360
python scripts/stage3_pipeline.py bc --run-dir "$RUN" --bc-steps 1000
python scripts/stage3_pipeline.py classifier --run-dir "$RUN" --classifier-steps 500
```

通过标准：至少有成功、失败、接触和 time-limit episode；训练/验证 episode 不重叠；BC 和 classifier checkpoint 能恢复；闭环评估使用独立 seed。

## P0-3：跑通完整 MuJoCo HIL-SERL

专用验证脚本 `scripts/verify_sim_hilserl.py` 已完成，职责如下：

1. 创建 MuJoCo scripted expert transition，写成 `train_rlpd.py` 可直接读取的 demo pkl。
2. 动态申请本机两个 Agentlace 端口。
3. 启动 `train_rlpd.py --exp_name=nubelax_sim --learner`。
4. 设置 `NUBELAX_SIM_INTERVENTION_EVERY=10` 后启动 `--actor`；仿真 Actor 使用可选 step sleep 模拟真实控制频率，给 Learner 的 JAX 首次编译留出时间。
5. 等待 Actor 上传指定数量 transition，Learner 完成少量更新并广播至少一次参数。
6. 校验 `checkpoint/actor_summary.json`、`learner_summary.json`、online buffer、demo buffer 和日志。
7. 终止并重新启动 Learner，验证 checkpoint 和 buffer 能恢复。

建议第一轮使用小规模参数：

```text
demo episodes: 20
actor steps: 160
    learner updates: 10
    batch size: 4
    intervention every: 10 steps
    simulated step sleep: 0.75 s (smoke default; full run may reduce after synchronization is proven)
    simulated episode length: 20 steps (forces upload acknowledgement during the smoke)
```

实际入口：

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH="$PWD/serl_robot_infra:$PWD/serl_launcher:$PWD/examples" \
python scripts/verify_sim_hilserl.py \
  --artifact-root /tmp/hilserl-p0 \
  --demo-episodes 2 --actor-steps 80 --learner-steps 2 \
  --intervention-every 10 --step-sleep 0.8 --episode-steps 20 \
  --require-gpu
```

通过标准：

- Actor 至少收到一次新网络；
- learner 的 `last_update_ids` 与 Actor 上传数量一致；
- intervention transition 数量符合注入频率；
- intervention transition 的 `dones=True`，且图像前后帧没有串 episode；
- checkpoint restore 后参数 finite，训练 step 单调递增；
- 仿真 fault 或 Actor 退出后不会无限等待或继续发动作。

注意：`train_rlpd.py` 的 Learner 需要非空 `--demo_path`，并且会等待在线 replay 达到 `training_starts`。只有离线 demo pkl 而没有 Actor，不能算完整 HIL-SERL 验收。

## P0-4：冻结真机 adapter 的可替换边界

在机器人型号确认前，先写接口和替身测试，不填真实 IP、TCP、相机序列号和 impedance 数值。

```text
RobotAdapter
  reset(seed/options) -> observation, info
  step(action) -> observation, reward, terminated, truncated, info
  pause() -> state
  close()
```

`info` 至少包含：

```text
episode_id
proposed_action
executed_action
intervene_action (optional)
observation_timestamp_ns
termination_reason
controller_mode
force/torque summary
```

Mock、MuJoCo 和未来真机 adapter 都要通过同一组契约测试。这样真机到位后只替换 transport 和设备采集，不改训练脚本的 replay/通信逻辑。

## P0-5：安全和恢复验收

真机前可以完全用 Mock 和 MuJoCo 验证软件层：

- action NaN/Inf/错误 shape 被拒绝；
- workspace、速度和旋转限制生效；
- stale session、重复 sequence、过期 deadline 被拒绝；
- HTTP timeout/503 后发送 pause，并锁住后续 step；
- reset 前不能自动清除 estop/fault；
- checkpoint、buffer 和 episode JSONL 分开恢复；
- Actor 只在确认 Learner 收到数据后继续下一 episode。

这些测试通过后，真机现场仍需重新验证控制器 watchdog、硬件急停和实际动作是否已经执行；软件 Mock 不能替代硬件安全测试。

## 今日执行顺序

```text
1. 在 hilserl Python 3.10 环境跑 compileall 和全量 tests
2. 重新跑 reproduce_stage2.sh
3. 重新跑 stage3 collect/bc/classifier
4. 已完成 verify_sim_hilserl.py 第一轮 sim Actor/Learner smoke test
5. 保存 run manifest、checkpoint、日志和 SHA-256
6. 再开始 RobotAdapter conformance test
```

第 4 步的第一轮 smoke 已通过，因此服务器、代码和仿真层面的 P0 主流程已经走通。下一步是扩大规模、验证重启/故障恢复，并开始 RobotAdapter conformance test；这仍不代表真机安全或真机成功率已经验收。

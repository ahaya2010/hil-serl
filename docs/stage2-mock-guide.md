# 第 3～5 天：无界面 Mock 开发指南

本阶段实现本机 HTTP 协议、Gym 环境和原始 RLPD Actor/Learner 联调。Mock 是离散运动学状态机，两路图像是合成诊断图；没有接触物理、插孔模型、真实摄像头或机器人连接。环境只接受 `nubelax-mock-v1` / `backend=mock`，不能直接替换成真机地址使用。

2026-09-10 审查复核与第 6～9 天之前的整改计划见 [审查回应](stage2-review-response-20260910.md)。原始产物现已另行归档到 [reports/stage2/runs/original-20260910/](reports/stage2/runs/original-20260910/)，新复核产物也保存到 `reports/stage2/`。二进制产物不进入 Git，复制仓库时须一并传递归档。

## 1. SSH 环境与验收入口

从仓库根目录执行：

完整复核入口：`bash scripts/reproduce_stage2.sh`。它按顺序运行协议测试、GPU 基线、1000 步联调和源码/文件系统/产物审计，失败即停止，打印本次报告目录。默认 Python 为 `/opt/conda/envs/hilserl/bin/python`，可通过 `HILSERL_PYTHON` 指定。不会覆盖历史报告。

也可以分项运行：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate hilserl
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg
export WANDB_MODE=disabled
python -m unittest discover -s tests -p 'test_stage2.py' -v
python scripts/verify_stage2.py --steps 1000 \
  --artifact-root ../hilserl-stage2-artifacts \
  --report /tmp/hilserl-stage2-review.json
```

已有环境已重新安装本地 robot 包以发现新增的 `nubelax` 包；重建环境后执行 `python -m pip install --no-deps -e ./serl_robot_infra`。版本继续使用 [环境锁定](../environment/README.md)。不需要 `DISPLAY`、X11、SpaceMouse 或 `PYNPUT_BACKEND=dummy`。

集成脚本生成 20 段合成成功示范，启动三个独立进程：HTTP Mock、`examples/train_rlpd.py --learner`、同一入口的 `--actor`。端口动态选择；Actor 执行 1000 步，Learner 执行 10 轮更新（每轮一次 critic-only 加一次联合更新，batch=4）。最终核对落盘数量、参数接收、纠正分流、图像帧关联和时间截断语义。通过返回 0，失败返回非零并在 JSON 内记录原因，子进程由脚本回收。

首次 JAX 编译需要额外时间；整体通常约 2 分钟，资源竞争可能延长。该检查占用 GPU，内存和磁盘取决于步数；不要把本阶段配置当成长期训练配置。

## 2. 单独运行和调试

```bash
python -m nubelax.mock_server --port 5100
```

另一个 SSH 终端可检查状态、故障和恢复：

```bash
curl --noproxy '*' http://127.0.0.1:5100/state
curl --noproxy '*' -X POST http://127.0.0.1:5100/estop -H 'Content-Type: application/json' -d '{}'
curl --noproxy '*' -X POST http://127.0.0.1:5100/clear_fault -H 'Content-Type: application/json' -d '{}'
curl --noproxy '*' -X POST http://127.0.0.1:5100/reset -H 'Content-Type: application/json' -d '{"seed":42}'
```

Mock CLI 只监听 `127.0.0.1`，Ctrl-C 结束。`NUBELAX_MOCK_URL` 设置环境地址，`NUBELAX_LOG_DIR` 设置 JSONL 目录；`NUBELAX_MOCK_INTERVENTION_EVERY=10` 每十步注入一次零动作纠正，默认关闭。这是测试注入，不是人工示范或实际遥操作。

参数入口见 `examples/experiments/nubelax_mock/config.py`。`--max_steps` 对 Actor 表示累计环境步数上限，对 Learner 表示累计更新轮数上限；恢复时必须高于已有进度。`--trainer_port`、`--broadcast_port` 应在同一组 Actor/Learner 中一致。`--checkpoint_path` 必须设置，Learner 还需要已有的 `--demo_path`；已有空 checkpoint 目录可以正常启动。

验收脚本配置的 Agentlace 端口随进程退出关闭。其依赖默认监听所有网卡且没有认证；在共享服务器使用时应通过既有网络隔离限制访问，不向公网映射训练端口。

## 3. 观测与动作契约

| 字段 | 形状 / 单位 | 约定 |
| --- | --- | --- |
| 策略动作 | `(6,)` float32，范围 `[-1,1]` | 基坐标系 xyz 平移增量和旋转向量增量；不是 Euler 增量 |
| HTTP 动作 | 7 个有限数值 | 策略六维后追加固定夹爪 0；服务支持夹爪增量字段 |
| 动作尺度 | xyz 每步 0.002 m；旋转每步 0.02 rad | 旋转左乘当前姿态，超姿态范围时保持原姿态 |
| `state` | `(1,19)` float32 | pose6、velocity6、force3、torque3、gripper1 |
| pose6 | xyz(m) + Euler xyz(rad) | HTTP 原始姿态是 xyz + quaternion xyzw；策略 state 姿态为 Euler |
| velocity6 | m/s、rad/s | 按固定 0.05 s 离散步长计算，不是实测速度 |
| `wrist_1` / `wrist_2` | `(1,128,128,3)` uint8 | BGR PNG 解码；两路目前使用同一合成画面，无深度 |
| `reward` | 0 或 1 | 距目标 `[0,0,0.02]` 小于 3 mm 且旋转向量范数小于 0.05 rad 为 1 |

`spec_only=True` 仅提供 spaces，不访问 HTTP、不初始化相机或输入设备，调用 reset/step 会报错。环境默认最高 20 Hz、40 步 episode、0.5 s HTTP 超时。xyz 边界为 `[-0.05,-0.05,0]` 至 `[0.05,0.05,0.1]` m，旋转向量每分量不超过 0.25 rad。这些数值是软件测试常量，不是已经批准的真机安全参数。

## 4. 状态机与故障约定

服务初始 `ready`；reset 创建新 session 后进入 `running`；pause、成功或看门狗转为 `paused`；急停为 `estop`，必须显式 clear_fault 才能再次 reset；超力进入 `fault`。客户端另有 `disconnected` 状态。客户端收到超时、HTTP 错误或损坏观测时，锁住后续 step，并尽力发送 pause；恢复须显式 reset。

每个 step 携带 `session`、单调递增的 `seq` 和 `deadline_ns`。reset/pause 更换 session，过期、重复或旧 session 的命令返回 409。动作命令不自动重试，因为超时不能证明动作未执行。deadline 使用本机墙上时钟，只验证同主机联调。

| HTTP 接口 | 请求内容 / 用途 |
| --- | --- |
| `GET /state` | 状态、pose、速度、力、session、seq、纳秒时间戳 |
| `POST /reset` | `{"seed":42}`，确定性初始化，并返回观测 |
| `POST /step` | `action`、`session`、`seq`、`deadline_ns`；返回实际执行动作、奖励、终止信息和观测 |
| `POST /pause`、`/estop`、`/clear_fault` | 空 JSON；暂停、锁存急停、显式清除故障 |
| `POST /faults` | `delay_next_s`（0～2）、`drop_next`（布尔）、`force_n`（有限数值） |

`drop_next` 注入的是执行前 HTTP 503；真实 socket 断开由自动测试关闭并重启服务器覆盖。绝对力大于 10 N 时不执行该步运动。2 s 看门狗在下次访问状态或执行请求时检查；Mock 请求间没有持续运动，**这不是实时线程、硬件急停或真机安全控制器**。

## 5. 数据、恢复与限制

Actor 同时保存原始策略动作、实际执行动作和纠正标记到按 episode UUID 命名的 JSONL，另记 policy 接收计数、时间戳、seed、动作尺度、标定占位标识、状态和终止原因。训练 transition 使用实际执行动作；纠正同时进入在线与示范队列。图像保存在 transition pickle 中，JSONL 没有相机视频或独立图像文件。

`dones = terminated or truncated`，`masks = 1 - terminated`，使时间上限结束轨迹但保留 bootstrap。由于示范队列抽取的纠正不保证连续，每条纠正另设 `dones=True` 作为存储片段边界，保留原 masks；不要将其统计为任务成功。回放采样已经检查前后图像关联。

数据以 `buffer/transitions_<actor_step>.pkl` 和 `demo_buffer/` 分块保存；捕获到的异常退出会保存尚未落盘的 transition，并标记片段结束。JSONL 实时 flush。SIGKILL、主机掉电、磁盘错误不保证最后一个分块完整；只读取可信来源的 pickle。

Agentlace 上传逐队列确认最后 ID。已验证服务器重启后，仍保留在客户端内存队列的数据可补传，重复确认不重复插入。长时断线超过队列容量、客户端同时退出、跨机时间误差、持久化去重和持续自动重连不在保证范围；Actor 检测到 episode 上传失败会暂停退出。初始化客户端仍沿用依赖的等待服务行为，独立启动时先运行 Learner；一键验收脚本有外层超时和清理。

训练 checkpoint 与 Actor 数据分别保存，不构成分布式原子快照。本阶段验证模型文件保存与基线 checkpoint 恢复；长时运行的断点一致性需在进入持续采集前专项补齐。

## 6. 下一阶段入口

审查后进入第 6～9 天：MuJoCo/EGL 无头最小插孔环境、录制与回放、BC/奖励分类器离线训练。两种环境应复用本阶段观测动作契约；真实机器人适配需要确认机器人控制 API、相机、力传感器、标定和现场安全参数后另行实现。

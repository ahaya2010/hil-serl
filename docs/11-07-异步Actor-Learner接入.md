# 异步 Actor–Learner：同时采集与训练

2026-11-07，按用户补充要求实现。公共入口以本文及[插入任务与视觉奖励](11-07-插入任务前缀与视觉奖励接入.md)为准。

## 1. 工作方式

这是 **异步 Actor–Learner**：

- **Actor 进程**：控制实机、推理、人工接管、视觉奖励判断、落盘。按原有操作键采集。
- **Learner 进程**：采样 demo/接管池和 online 池，更新 SAC 的 critic/actor/temperature，保存 checkpoint，广播 actor 参数。
- **Agentlace**：沿用原仓库的 `TrainerServer`、`TrainerClient` 及参数广播通道。两进程独立运行。

本适配采用**完整回合提交、下一回合换参数**的边界：

1. Actor 本回合继续执行固定版本策略，Learner 同时训练已有数据。
2. Actor 正常停机、落盘、提交 replay 后，将回合 ID＋commit SHA256 交给 Learner。后台核验通过才加入训练池。
3. Actor 可以开始下一回合或独立复位，Learner 继续训练并接收数据。
4. Learner 每 50 个 updates 广播 actor 参数；Actor 只保留最新版本，下一插入回合开始前应用和预热。
5. 每步 command 中仍记录实际策略版本与控制来源；接管动作按真实执行值保存。

当前实现针对同一台机器、同一个 replay 文件系统：网络传的是轻量提交描述，图像由 Learner 从已经提交的 replay 读取，避免再复制一套大型图像 buffer。参数通过真实 Agentlace 网络通道传递。没有逐步传输尚未完成的回合；因此中止/异常半回合不会先进入训练再等待撤销。独立远程机器若不共享数据路径，需要另加图像传输或共享存储。

## 2. 使用前提与当前状态

先完成：人工标注 → 新视觉分类器训练 → 独立 test 整回合奖励验收 → 正式插入前缀清单。参考[前置命令 A–D](11-07-插入任务前缀与视觉奖励接入.md)。

当前旧分类器的验收仍是 `not_ready`。**没有启动正式 SAC，也没有连接实机测试自动奖励。** 已完成两个独立进程的网络通信测试、合成设备采集到后台核验/history8 的测试。真实 SAC 与 Actor 同 GPU 并行时的相机/控制时序，留待分类器合格后的少量现场回合验证。

## 3. 终端 A：启动 Learner

将下文 `luoshi_prefixes` 设置为前置 D 生成的正式 `prefixes.json`。人工标注预览清单不能用于正式训练。

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-session.env
luoshi_root="$PWD/runs/luoshi_hil/insertion-v4"
luoshi_buffers="$luoshi_root/replay"
luoshi_bc="$luoshi_root/experiments/bc-v4-history8-to30000-20261103-175642/checkpoints/step_00012000"
luoshi_audit="$luoshi_root/experiments/online-audit-20261106/summary.json"
# 使用刚完成“生成正式插入训练清单”步骤得到的变量：
: "${luoshi_prefixes:?请先设置为已验收的正式prefixes.json绝对路径}"
luoshi_learner="$luoshi_root/experiments/sac-async-$(date +%Y%m%d-%H%M%S)"
printf 'Learner目录：%s\n' "$luoshi_learner"

bash scripts/luoshi_python.sh -B scripts/luoshi_train_sac.py \
  --bc-checkpoint "$luoshi_bc" --audit "$luoshi_audit" \
  --buffers "$luoshi_buffers" --insertion-manifest "$luoshi_prefixes" \
  --output "$luoshi_learner" --serve \
  --warmup 500 --updates 1500 --batch-size 16 \
  --checkpoint-period 250 --publish-period 50 \
  --online-utd 1 --online-capacity 100000
```

Learner 先检查视觉验收、加载插入前缀、验证 BC→SAC 的确定性动作一致，并预编译 critic 和联合更新路径。看到 `Actor–Learner ready`，且目录中出现 `ready.json`，才启动 Actor。

`--serve` 会保持服务：先做 500 critic warmup＋1500 联合更新；其后每收到一个**已核验的新 online transition**，增加 1 次更新额度（`--online-utd 1`）。额度用完则显示 `waiting_for_online`，收到新回合继续训练。这样没有新数据时不会无限重复更新旧数据。

采样仍为 50% demo＋人工接管 / 50% online。容量限制只作用于内存采样池，历史原始数据与 replay 不删除。初始人工专家池保留；新增 online 和新增人工纠正各有容量上限。

## 4. 终端 B：启动 Actor

在这个新终端，将终端 A 打印的 Learner **绝对目录**赋给 `luoshi_learner`。终端之间变量不会自动共享。

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-session.env
luoshi_root="$PWD/runs/luoshi_hil/insertion-v4"
luoshi_buffers="$luoshi_root/replay"
# 先设置 luoshi_learner 为终端 A 打印的绝对目录。
: "${luoshi_learner:?请设置为终端A打印的Learner目录}"
luoshi_actor="$luoshi_root/experiments/actor-$(date +%Y%m%d-%H%M%S)"

bash scripts/luoshi_python.sh -B scripts/luoshi_actor.py \
  --config "$LUOSHI_SESSION_CONFIG" --learner-output "$luoshi_learner" \
  --buffers "$luoshi_buffers" --run-root "$luoshi_root" \
  --output "$luoshi_actor" --seconds 120 --execute
```

Actor 从 `ready.json` 获取对应的 SAC 初始化 checkpoint、端口和已验收奖励模型路径，并核对配置。随后获取最新广播 actor 参数。此处使用 Learner 创建的 SAC 分布，均值初始化来自 BC12000；不要直接拿 BC 的方差头当作 SAC 探索分布。

默认确定性推理用于首批实机检查。确认行为后，可增加 `--policy-sampling stochastic` 开启 SAC 分布采样；`--policy-seed` 可指定种子。可增加 `--compress-raw` 在设备退出后做无损压缩。

### 操作顺序

- 回合间菜单：回车准备下一条插入；`r` 进入独立复位；`q` 退出 Actor。
- 插入回合：`s` 准备设备；鼠标/`t` 人工控制；回中后 `p` 交还策略；空格保持。
- 分类器 `p > 0.85`：保存成功终局奖励 1，结束回合。
- `f`：失败；`x`：截断；回合内 `q`：结束该回合。回到菜单再 `q` 才退出整个 Actor。
- 视觉模式中 `y`：人工报告成功并停止，作为待复核 `unlabelled` 保留，不伪造分类器奖励。
- 独立复位：先在菜单选 `r`，进入后 `s` 准备，鼠标回中按 `r` 执行已有法兰 -Z 后退 10 cm，空格中止，`q` 返回菜单。复位不写训练 replay。

出现设备异常时 Actor 停止，先检查 report/退出状态。程序没有增加额外速度、角度、位移限制，保持现有参考遥操实现。

## 5. 如何确认确实在并行

在 Actor 控制/采集时，观察 Learner：

| 文件/输出 | 含义 |
|---|---|
| `progress.json` / `SAC ...` 输出 | 更新步数继续增加；额度耗尽时等待新回合 |
| `incoming/<回合>.json` | 提交已接收并持久化，尚不等于入训练池 |
| `incoming/<回合>-result.json` | `validated`：后台通过；`loaded`：已经加入训练池；`rejected`：有原因，未加入 |
| `async-data.json` | 已加入的新 online 步数、内存 online/human 池大小 |
| `latest.json` | 最新落盘 checkpoint |
| Actor 目录 `actor-policy.json` | 已应用的 actor 参数 SHA256、Learner step、参数来源 |
| Actor 的 `outbox/` | 尚未确认传输的轻量描述，可重试 |
| Actor 的 `receipts/` | 已确认排队的描述，不代表已经训练 |

Actor 每轮菜单前显示最近回合核验状态。若看到 `rejected`，查看对应原因并核对原数据；不会将它悄悄加入训练。网络临时中断时原始采集仍保存在正式 replay，未确认描述留在 outbox；再次使用同一 Actor `--output` 目录可重试。重复描述只会入池一次。

广播切换后 `policy.checkpoint` 为 null，`bootstrap_checkpoint` 记录启动文件，`parameter_source=agentlace_learner`，`version` 为实际 actor 参数哈希，避免把启动文件误当成当前权重。

## 6. 停止与恢复

先结束当前 Actor 回合并等设备正常退出，再在菜单 q 退出。Learner 终端 Ctrl+C 会保存当前 checkpoint 并正常关闭服务。

恢复 Learner 时使用新的输出目录和 `--resume` 指向其 `latest.json` 中的 checkpoint。若上一轮接收了新数据，应先更新 online 审核及正式插入前缀清单，再恢复；已有训练/验证分组保持不变。尚未被 Learner 装载的回合仍在磁盘 replay/incoming，可由重新审核纳入，不删除原数据。

当前不自动把新实机回合划入原有离线验证集；已冻结的验证/test 不被在线训练污染。后续评估用另外安排的实机测试回合，不用训练数据上的成功率替代。

## 7. 模块与检查结果

- `serl_robot_infra/luoshi_env/actor_learner.py`：Agentlace 服务、回合后台核验、去重、参数邮箱、哈希和版本绑定。
- `scripts/luoshi_train_sac.py --serve`：并行 Learner、更新额度、动态 replay、参数发布与 checkpoint。
- `scripts/luoshi_actor.py`：持续 Actor、插入/复位菜单、回合间更新参数。
- `serl_robot_infra/luoshi_env/policies.py`：应用收到的 actor 权重后预热，记录真实版本。
- `tests/test_luoshi_actor_learner.py`：两个独立进程、真实 Agentlace TCP 通信；并行接收/广播、去重、拒绝不匹配、延后换参。
- `tests/test_luoshi_insertion_pipeline.py`：合成完整回合 → replay → 后台核验 → history8；成功终止及 reset 排除。

证据目录：`runs/luoshi_hil/insertion-v4/experiments/insertion-plumbing-checks-20261107/`，包含 `actor-learner-ipc.log`、`async-ingestion-pipeline-tests.log`。IPC 测试使用合成参数，没有在未验收的真实分类器上启动 SAC。后续现场先检查少量回合的控制周期、相机时效、接管即时性、视觉触发和参数切换，再扩大采集。

本轮合计 **35 项回归检查通过**；Learner 使用未验收的标注预览清单启动时，在创建服务和训练前被拒绝。完整机器可读结果为同目录 `completion.json`，包含本次源码哈希。

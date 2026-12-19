# 珞石右臂：遥操采集、接管、标签与存储操作说明

适用当前工作站，2026-10-27 核对。入口为 [scripts/luoshi_right_hil.py](../scripts/luoshi_right_hil.py)。控制用户确认的 ZED 视角右臂，使用当前**左臂上的 D405** 作为腕部视觉输入，ZED Mini 作为全局视觉；实际安装侧写入数据配置，无需移相机。

**最新真实 demo 已正常完成 487 步并标记 failure，原始相机、机器人状态、动作和 replay 重载均通过核验，下使能与退出已确认。** 详见 [本回合数据与时间验收](reports/luoshi/10-27-右臂487步遥操数据验收.md)，包含回放和产物总目录。运动参数直接读取原 SpaceMouse 脚本，当前为 1.3 m / 145°；软件接收时间对齐通过，但不是曝光同步。入口支持「策略→接管→交还→再接管」及自动存储，真人反复接管仍需另采验收。当前 online 的 policy 是 `zero_hold_stub`，交还后保持不动；单右臂入口尚未接入训练好的 BC/SAC checkpoint，不能把它称为学得策略的插拔 rollout。当前 CLI 没有 `--checkpoint` 参数。

完整性排查后，已补齐**离线纠标、排除旧回合后重录、原始回合与指定 buffer 的一致性验收、运行库脱离 `runs/` 的检查**。操作见第 14、15 节。当前可用的是采集与数据管理流程；学习策略 rollout、自动成功分类器、夹爪控制/反馈仍未完成，不能把这些写成已实现。

## 1. 打开终端，先执行公共配置

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-right-collection.env
luoshi_buffers="${luoshi_buffers:-$PWD/runs/luoshi_hil/right-live-replay-speed100}"
```

本机配置 [luoshi-right-collection.env](../configs/local/luoshi-right-collection.env) 已填入此前确认的右臂/本机地址、两台相机序列号和 Python 3.10 环境；它在 `configs/local/` 内，已被 Git 忽略。换机器时重新配置该文件。命令必须在交互终端运行，按键直接生效，不用回车；保持终端获得键盘焦点。

启动脚本会自动读取 `configs/local/ar5-runtime.env`。Python 和 HID 原生依赖现分别放在用户目录 `~/.local/opt/luoshi-runtime/py310/vendor`、`~/.local/opt/luoshi-runtime/native/ubuntu24-amd64/usr/lib/x86_64-linux-gnu`，不再借用 FR3 runs；缺失目录和 HID 排障见第 12、13 节。

启动前正常退出旧的右臂控制程序。**Ctrl+Z 是暂停进程，不是退出**，可能保留设备占用；旧会话应从其终端正常停止。不要在此入口运行期间另启原 SpaceMouse、拖拽或复位脚本控制同一右臂。本文命令只供你执行，本次编写说明没有启动机器人运动。

当前每轴最大速度为 **100 mm/s、20°/s**，死区 0.08、RT 积分周期 1 ms，与已调好的示例一致，见 [速度核对记录](reports/luoshi/right-speed-parity-20261027.md)。入口通过 AST 读取 `xcore/example/spacemouse_cartesian_rt.py` 的参数，不执行该脚本。此次检查实际值是相对启动姿态 **1.3 m / 145°**、输入/反馈看门狗 **250 ms**、回调间隔上限 **20 ms**。旧版文档中的 5 cm / 10°、150 ms 已不适用；额外的实测位移/跟踪误差阈值也未在当前入口启用。每次以启动打印和本回合 `session.json.teleop_reference/runtime_guards` 为准，不会自动移动到默认姿态。本次数据流程修复没有更改运动参数。

## 2. 纯人工遥操采 demo

运动参数对照、撤销的额外阈值和逐帧验证见 [SpaceMouse 原实现对齐报告](reports/luoshi/10-27-spacemouse-reference.md)。每次以启动打印及本回合 `session.json.teleop_reference` 为准。

执行公共配置后，复制本段：

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-right-collection.env
luoshi_buffers="${luoshi_buffers:-$PWD/runs/luoshi_hil/right-live-replay-speed100}"
luoshi_run="$PWD/runs/luoshi_hil/right-live-demo-$(date +%Y%m%d-%H%M%S)"
bash scripts/luoshi_python.sh -B scripts/luoshi_right_hil.py \
  --backend live --execute --mode demo --seconds 120 \
  --d405-serial "$LUOSHI_HIL_D405_SERIAL" \
  --zed-serial "$LUOSHI_HIL_ZED_SERIAL" \
  --buffers "$luoshi_buffers" \
  --output "$luoshi_run"
```

1. 等待显示“图像已就绪”；60 秒内按 `s`。此时连接、准备并使能右臂，以当前 TCP 位姿为起点。
2. 等待 `RECORDING`，移动 SpaceMouse 进行示教。无需一直按住鼠标按钮，松开旋钮回中后保持。
3. 完成后按 **`y` 成功**；明确失败按 **`f` 失败**；想中断、稍后重来按 **`x` 截断**。
4. 程序自动停止、下使能、保存并退出。等待最后打印 JSON 报告和返回 shell 提示符，再开始下一回合。

成功且正常完成的 demo 自动进入 `demo_buffer`，同时进入完整 `buffer`。失败、截断回合仍保存原始数据及有效 transition，但不作为成功示教加入 `demo_buffer`。`demo` 中按 `p` 不会切给策略；空格暂停后按 `t` 恢复人工。

**每次命令运行一条回合。** 下一条重新执行本节命令，产生新 `luoshi_run`；沿用同一个 `luoshi_buffers` 会追加回合，不覆盖旧数据。

这里没有 `r` 自动复位或回合内“撤销重录”。每回合退出并确认停止后，在现场按既定流程重新准备工件/起始姿态，再运行下一条。要让上一条不进入后续数据集，先按第 14 节排除它；仅按 `x` 或重新运行并不会删除旧 transition。

## 3. 在线接管：可以任意多次接管与交还

**当前 `online` 没有加载模型，也不启动训练。** `p` 进入 `zero_hold_stub`，每步返回六维零速度，表现为保持当前位置。最新真人回合中，第 551 步的 `p` 确实生效，约 0.76 秒后鼠标输入重新接管；1143 条完整数据和 419 条接管数据均已重载核验。按键与路由详见 [online 策略说明和本回合验收](reports/luoshi/10-27-online保持策略与接管验收.md)。

执行公共配置后，复制本段：

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-right-collection.env
luoshi_buffers="${luoshi_buffers:-$PWD/runs/luoshi_hil/right-live-replay-speed100}"
luoshi_run="$PWD/runs/luoshi_hil/right-live-online-$(date +%Y%m%d-%H%M%S)"
bash scripts/luoshi_python.sh -B scripts/luoshi_right_hil.py \
  --backend live --execute --mode online --seconds 120 \
  --d405-serial "$LUOSHI_HIL_D405_SERIAL" \
  --zed-serial "$LUOSHI_HIL_ZED_SERIAL" \
  --buffers "$luoshi_buffers" \
  --output "$luoshi_run"
```

建议第一条按下面的顺序操作：

```text
s：开始回合，初始为 hold
  ↓ 等待 RECORDING，旋钮回中
p：进入 policy（当前为保持占位策略）
  ↓
t 或移动鼠标：第 1 段人工接管
  ↓ 旋钮回中，再按 p
p：交还 policy
  ↓
t 或移动鼠标：第 2 段人工接管
  ↓ 旋钮回中，再按 p
p：再次交还；以上过程可以重复
  ↓
y 成功 / f 失败：结束整条回合并自动保存
```

按 `p` 时若旋钮仍有非零输入，会保持人工控制而不交还。只把旋钮放回中间**不会自动交还**。切换来源时会更新控制 epoch 并丢弃旧 chunk 剩余点。

**online 要先按一次 `p`，再接管。** 若从 `s` 开始一直人工操作，策略从未运行，`takeover_id` 为 0，这些数据会保存到完整 `buffer`，不会冒充策略接管片段。纯人工采集应使用 `demo` 模式。

当前保持策略不会自动移动或插拔；当前示教与接管的原始图像、动作、反馈、标签照常保存。真正使用学习策略 rollout 仍需接入与此单右臂输入/动作契约匹配的模型，不能直接使用历史十二动作双臂 checkpoint。

## 4. 按键速查

所有字母键直接按下即可，不用回车。这里没有把 SpaceMouse 的两个按钮设为成功/失败按钮。

| 按键 / 动作 | 行为 |
|---|---|
| `s` | 相机就绪后开始一条回合；开始准备和使能右臂 |
| 移动 SpaceMouse / `t` | 人工遥操或接管；超过死区的鼠标运动可触发接管 |
| 旋钮回中后 `p` | online 交还策略；demo 忽略 |
| 空格 | 锁存暂停保持；旋钮即使仍偏离中心也不会自动恢复 |
| 暂停后 `t` | 恢复人工；online 也可回中后 `p` 交还策略 |
| `y` | 标记整条回合成功，停止并保存 |
| `f` | 标记整条回合失败，停止并保存 |
| `x` | 中止并截断，保留已有有效数据；**不删除文件** |
| `q` / Ctrl+C | 中止退出并清理；不作为成功/失败标签使用 |

每条回合上限由 `--seconds 120` 控制。未按 `y/f` 而到达上限，会自动记为 `unlabelled / time_limit` 截断，不自动算失败或成功。要正常标注结果，在超时前按 `y/f`；按键结束后无需再执行保存命令。控制/写盘/清理发生错误时，以最终报告为准，不能仅凭已经按过 `y` 判断记录有效。

## 5. 哪些标签自动打，成功失败怎么打

**控制来源和接管标签自动打；最终成功/失败目前由人按 `y/f` 打。** 没有接入自动成功分类器。

| 信息 | 保存方式 |
|---|---|
| `action_source` | 自动记录 `human` / `policy` / `hold` |
| `takeover_id` | 进入人工接管段时自动递增，交还后再接管产生新的段号 |
| `control_epoch` | 控制来源切换/暂停时自动更新，用于识别旧命令边界 |
| 回合、step、命令 sequence | 自动编号；重读时检查重复和连续性 |
| 策略来源 | 自动记录 `policy_kind=zero_hold_stub`、版本和 chunk 点号 |
| 成功/失败 | 你按 `y/f`；回合结局在 `episode/episode.json` |
| 超时/中止/异常 | 自动保存原因，按截断处理已有完整 transition |

导出的训练格式中：

- 成功：末条 transition `reward=1`、`terminated=true`、`mask=0`。
- 失败：末条 `reward=0`、`terminated=true`、`mask=0`。
- 超时/中止：末条 `reward=0`、`truncated=true`、`mask=1`；不补造缺失的下一观测。
- 完整 buffer 中只有回合最后一条 `done=true`。接管 buffer 为防止不连续片段在图像 replay 中串接，单条存储边界 `done=true`；真实终局看 `infos.terminated/truncated`，不要把这一存储边界当成“每一步都完成任务”。

`report.json` 的 **`status=passed` 表示采集流程通过**，不等于任务成功。任务结局看 `outcome`；终局详细记录看 `episode/episode.json`。

当前记录的 task 仍为 `single_right_pipeline_validation`，带 `task_training_eligible=false`，用于本轮采集/接管链路验证。真人来源会记录为 `human_spacemouse_keyboard`，不会被伪装成合成数据；这批记录也不会自动混入旧仿真/双臂插拔训练集。

## 6. 自动存在哪里

上面命令中的 `$luoshi_run` 是本回合目录，`$luoshi_buffers` 是跨回合共享的 buffer 目录。

```text
runs/luoshi_hil/right-live-demo-时间戳/       # 或 right-live-online-时间戳
├── session.json                          # 设备、动作速度、视觉用途、源码 hash
├── right_wrist/                          # 逻辑腕部通道：本轮实际为左臂 D405
├── scene/                                # ZED 原始图像和时间戳
├── robot/
│   ├── initial-state.json
│   ├── submitted.json                    # 提交给控制进程的动作
│   ├── feedback.json                     # 实际状态、鼠标输入及派发标记
│   └── report.json                       # 退出/清理结果
├── episode/
│   ├── session.json
│   ├── step-000000.npz                    # obs/action/next_obs/时间与动作标签
│   ├── ...
│   └── episode.json                      # 步数、成功/失败/截断及原因
└── report.json                           # 总状态、结局、buffer 数量

runs/luoshi_hil/right-live-replay-speed100/
├── buffer/                               # 完整轨迹，包括失败和有效截断
├── demo_buffer/                          # 成功的纯人工 demo
├── intervention_buffer/                  # online 人工接管片段
└── commits/                              # 三份 buffer 原子提交的计数/hash 清单
```

原始图像和步骤在运行中持续写盘；步骤包含该 transition 引用的机器人反馈、动作与时序。完整 `robot/feedback.json`、`submitted.json` 在退出清理阶段写出，强杀时可能缺失，不能声称全部机器人原始流都已实时持久化。**三份 replay buffer 在回合停止、落盘完成后自动导出**。所以运行中暂时看不到新的 buffer 提交不代表没录制。提交标记只在三份文件全部写完后发布；读取器忽略未提交的孤立文件。累计计数只读取清单，不会在每次退出时把历次图像全部加载进内存。

`online` 最终按 `f/x` 时，之前已完成且有效的接管片段仍会进入接管 buffer；`demo` 失败不会进入成功示教 buffer。切换为新速度后使用本手册的 `speed100` 目录；旧速度、shadow、synthetic 与 live 的契约不能混用，程序会在采集前检查。

## 7. 图像、动作、状态怎样对齐

- 按 20 Hz 形成 `(obs, action, next_obs)`，原始相机流和机器人反馈独立采集。
- 使用同一主机的单调时钟，同时保留相机 SDK 原始时间戳。
- `obs` 仅引用截止时刻前已经保存且已经收到的图像/状态；`next_obs` 中的机器人反馈必须在该 action 的派发标记之后。
- 检查机器人接收年龄 ≤50 ms、相机接收年龄 ≤100 ms、两相机接收时间差 ≤50 ms；异常会中止，不用未来图像或补零数据伪造对齐。
- 每条 transition 的时间边界、命令序号、动作来源和原图路径均可离线追溯。D405 RGB 对齐深度另存；这里是接收时间对齐，**未声称相机曝光硬件同步**。

## 8. 每回合结束后，一条命令验收

在同一终端执行，`$luoshi_run` 保留刚才的回合路径：

```bash
bash scripts/luoshi_python.sh -B scripts/verify_luoshi_right_hil.py \
  --run "$luoshi_run" \
  --buffers "$luoshi_buffers" \
  --output "${luoshi_run}-verification"
```

这是离线命令，不连接机器人。它重读步骤、命令、派发反馈、实际状态和引用图像，核对原始文件 hash，并要求**该回合确实存在于指定 buffer 且内容逐值一致**；空目录、别的回合或被修改的原始标签不能通过。随后只将该回合三种分流载入 HIL-SERL 图像 replay，避免一次加载全部历史图像。输出 `verification.json`、`pipeline.png`、`pipeline.mp4`；预览视频在这一步生成。验收输出目录必须是新目录，第二次验收时换一个后缀。`outcome` 是原始结局，`effective_outcome` 是离线复核后在当前 buffer 中生效的结局，`reviews` 保存更正原因。

快速看结局和累计数量：

```bash
cat "$luoshi_run/episode/episode.json"
cat "$luoshi_run/report.json"
```

若程序被强制中断，可从已原子保存的步骤恢复至新的 buffer 目录：

```bash
bash scripts/luoshi_python.sh -B -m luoshi_env.right_pipeline \
  --episode "$luoshi_run/episode" \
  --buffers "${luoshi_run}-recovered-replay"
```

缺少正常终局标记时会按 interrupted/truncated 恢复，不能恢复成成功 demo；丢失的未完成动作不会被猜测补齐。恢复命令只证明已提交步骤可导出，不代表 SDK 清理、原始反馈日志或完整验收通过。若原回合在其他 buffer 已提交，不要把两个副本重复合并进同一训练集。

## 9. 已验证范围和后续入口

现有证据包括真实相机/右臂只读反馈的 shadow 采集、重复接管的自动输入测试、三 buffer 分流及 HIL-SERL 重载；新真人入口的完整运动采集仍需现场按本说明运行验收。本次核对了命令参数、按键逻辑、标签/分流和验收入口，没有自动启动实机。

- [工作总目录](luoshi-work-index.md)
- [采集与接管实现、shadow 验证和文件索引](reports/luoshi/right-hil-pipeline-20261027.md)
- [与现有遥操速度对齐的检查记录](reports/luoshi/right-speed-parity-20261027.md)

后续接入学习策略时需要单右臂六动作、23 维状态、两路图像及当前速度契约一致的 actor；当前占位 policy 的 `p/t` 操作和标签管线可沿用。本文不提供不存在的 checkpoint rollout 命令。

## 10. 启动报 EStop / Robot startup failed

2026-10-27 的 [失败回合](../runs/luoshi_hil/right-live-demo-20261027-202424/report.json) 中，[启动前状态](../runs/luoshi_hil/right-live-demo-20261027-202424/robot/initial-state.json) 已是 `operation_state=idle`、`power_state=PowerState.estop`。**idle 不代表急停已解除。** SDK 日志显示切换自动模式 `setOperationMode` 返回 `-3`；反馈帧、提交命令和 RT 回调均为 0，尚未开始采集 transition。不能据此判断具体是哪一个急停按钮或安全回路触发，需现场查看控制器。

处理顺序：

1. 在现场查看右臂控制器/示教器的急停状态与原因，按正常现场流程解除并恢复。采集程序不会自动执行急停恢复或绕过安全状态。
2. 如需确认状态，退出其他右臂控制会话后执行下面的**只读检查**，它不会使能或启动运动。输出会直接显示 `power_state`；`estop/gstop/unknown` 仍不能开始 live。
3. 状态恢复为允许启动的 `off/on`，且机械臂空闲静止后，重新执行本手册第 2 或第 3 节的命令。重新生成 `luoshi_run`，不要覆盖失败回合目录。

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-right-collection.env
bash scripts/luoshi_python.sh -B scripts/luoshi_action_chunk_probe.py \
  --mode observe \
  --output "runs/luoshi_hil/right-state-check-$(date +%Y%m%d-%H%M%S)"
```

不要把 `xcore/example/recover_joint.py` 当成单纯急停恢复命令：它会连接双臂并启动 `MoveAbsJ` 回位运动。本问题不需要通过双臂运动排除。

本次软件修复：启动时再次读取 power state，`estop/gstop/unknown` 在任何模式切换、清错或使能请求前拒绝；错误消息附 SDK 方法名；父进程等待子进程清理后合并原始错误，避免被通用 `Robot startup failed` 掩盖。新增报告字段 `motion_requested`（选择了 live）、`power_on_confirmed`（启动中确认上使能）、`rt_loop_started`（RT 循环启动调用成功）及 `failed_phase`；`motion_enabled` 不再仅由 `--backend live` 决定。启动中确认使能不等于退出后仍有电机使能，退出状态另看 cleanup 结果。

原失败记录中的 `motion_enabled=true` 是旧代码按 live 模式填写的值，不是实测运动/使能证据；原记录保留，不修改。该次 [robot/report.json](../runs/luoshi_hil/right-live-demo-20261027-202424/robot/report.json) 的 `cleanup_confirmed=false` 也保留，不能当作正常退出验收。

修复验证：[急停与错误传播测试](../runs/luoshi_hil/right-estop-startup-20261027/startup-tests.log)、[动作流回归](../runs/luoshi_hil/right-estop-startup-20261027/chunk-regression.log)、[采集/存储回归](../runs/luoshi_hil/right-estop-startup-20261027/right-regression.log)。全部只使用假 SDK 或离线数学；修复过程中没有连接实机或尝试解除急停。

## 11. 按 s 后动一点就停 / Worker requested stop

本次现场记录：[right-live-demo-20261027-203625](../runs/luoshi_hil/right-live-demo-20261027-203625/)。SDK 日志显示已使能、启动 RT，约 0.45 秒后进入停止；机器人子进程卡在 `stopLoop`，后续下使能和原始异常写盘没有执行。这解释了报告缺少 `children.robot`、使能字段为 null、只有通用 `Worker requested stop`，**但不能凭此确定最初触发的是哪一项保护**。

原代码额外复制了慢速 5 cm 测试的 `|dq| > 0.25 rad/s` 停止阈值，而已调通的 SpaceMouse 原脚本没有此阈值。已保存样本最大为 0.1822 rad/s，末尾输入增大；下一帧可能越界，但触发帧尚在旧进程内存、没有保存，因此这只是候选原因。

现场确认右臂停止并下使能后，仅清理了此回合卡住的机器人子进程；其父进程随后退出。只读复查已确认 `PowerState.off`、idle、静止，连接释放正常。没有自动急停复位、再次使能或移动机器人。

软件更新：

- 机器人通过独立 Pipe 在进入 SDK 清理前传回具体异常、最后反馈、命令、跟踪误差与回调间隔；父进程及时写入 `$luoshi_run/robot-lifecycle.json`，不依赖清理之后的 Queue 发送线程。
- 停止时先请求回调返回 `setFinished()`，等待最多 0.5 秒；随后 `stopMove`，确认下使能，保存反馈，最后进入 `stopLoop`。回调结束标记不是控制器 ACK；`stopLoop` 是否恢复正常还要实机复测。
- 机器人子进程持有独占锁。即使 SDK 清理卡住、父进程已打印报告，第二个本采集入口也不能连接该臂。此锁不约束未采用此锁的原始 xcore 脚本，不能并开两套控制器。
- 当时移除了额外复制的 0.25 rad/s 关节停止阈值，关节速度继续真实记录。其后代码改为读取参考脚本参数；**当前范围与看门狗见第 1 节**，不要再使用本节早期记录中的 5 cm / 10°、实测位移 6 cm、跟踪误差 10 mm / 2°、150 ms 作为现行保护承诺。此处历史修复不表示已完成满速实机验收。
- 报告新增 `power_off_confirmed`、`robot_cleanup_confirmed` 和最后清理阶段。清理未确认会明确打印 PID，不再被原错误遮住；不会自动杀掉一个尚未现场确认停止的控制进程。

重试继续使用第 2 节原命令，新的回合目录自动生成。首条回合先让鼠标回中保持几秒，再小幅移动并回中，按 `x` 验证正常停止、下使能、保存和返回 shell；正式成功 demo 再用 `y`。如果仍停止，请提供本回合 `report.json` 与 `robot-lifecycle.json`，其中现在有触发原因。不要删除旧回合或覆盖原证据。

8 条已提交 transition、18 个引用相机帧已逐值重读验证，完整 buffer 的 8 条均可装入真实 HIL-SERL replay。原始回合仍为 aborted，`demo_buffer=0`、`intervention_buffer=0` 正确，未把异常回合改标成功。

[排障与验证报告](reports/luoshi/10-27-right-stop-fix.md) · [本轮产物总目录](../runs/luoshi_hil/right-stop-fix-20261027/10-27-排障产物总目录.md)。47 项针对性离线测试通过；合成回合 50 条、两次接管共 20 条重载校验通过；这些不代替真人实机运动验收。

## 12. 启动报 LUOSHI_VENDOR_DIR is not a directory

2026-10-27 已处理。`configs/local/ar5-runtime.env` 原本引用 `runs/fr3_usb_insert/vendor` 和两个 `deps-root` 库目录，这些目录已不存在。此报错发生在 Python 启动前，不涉及机器人连接或使能。

修复内容：

- 从 SDK 自带安装脚本指定的 Stereolabs 官方下载地址恢复 **pyzed 5.5 / CPython 3.10 / Linux x86_64**，隔离安装到 `~/.local/opt/luoshi-runtime/py310/vendor`。安装使用 `--no-deps`，保留 NumPy 1.26.4 和 OpenCV 4.10.0。
- 本机 `ar5-runtime.env` 的 `LUOSHI_VENDOR_DIR` 改到上述稳定目录；`LUOSHI_LIBRARY_PATH` 保留现有 hilserl 环境的 lib，移除已失效的 FR3 解包库路径。ZED SDK 仍使用 `~/.local/opt/zed-5.5`。原配置已备份在同一 Git 忽略目录中的 `ar5-runtime.env.before-vendor-repair-*` 文件，其他部署配置不变。
- 启动脚本的报错现在会给出缺失的具体目录及应检查的环境文件，避免只显示变量名。

验证：启动脚本 Bash 语法、缺失目录诊断、采集入口 `--help`、NumPy/OpenCV/RealSense/SpaceMouse/pyzed/xCore 原生扩展导入均通过。D405 与 ZED Mini 均枚举到预期设备。**本次没有构造或连接机器人对象，没有进行运动或相机图像流验收。**

[验证记录](../runs/luoshi_hil/right-runtime-fix-20261027/verification.json) · [采集入口帮助输出](../runs/luoshi_hil/right-runtime-fix-20261027/entry-help.txt)。wheel、校验值和安装信息也保存在 `~/.local/opt/luoshi-runtime/py310/`。

现在重新执行第 2 节完整命令即可，记得重新赋值 `luoshi_run`，为本次运行生成新目录。不要仅创建一个空的 vendor 目录绕过检查，那不能恢复缺失的 SDK 包。

## 13. HID API is probably not installed / FR3 runs 误删后恢复

这次失败发生在 `open_spacemouse`，0 步、未使能。用户确认删除 FR3 runs 后，进一步确认缺失的不止 pyzed，还有原先放在 FR3 deps-root 中的 `libhidapi-hidraw.so.0`。Python 导入成功不能代替原生库和设备实际打开检查。

**已恢复 HID 原生库，并加入本机 `LUOSHI_LIBRARY_PATH`。** 正式入口增加原生符号检查，会在启动相机和提示按 `s` 前报出缺失依赖。详见 [依赖恢复清单、已验证内容与总目录](reports/luoshi/10-27-runtime-dependencies.md)。

已实际同时打开鼠标和两路相机：鼠标读取 4,998 次、D405 146 帧、ZED Mini 92 帧，图像保存与重读、设备关闭均通过。鼠标静止期间没有新轴数据包，这不等于已完成运动跟随验收。原有 8 条珞石 buffer 重载通过；合成 50 条、两段接管 20 条的存储回环验证通过。本次未连接机器人。

可单独执行不连接机械臂的自检：

```bash
source configs/local/luoshi-right-collection.env
bash scripts/luoshi_python.sh -B scripts/check_luoshi_right_runtime.py \
  --devices --seconds 3 \
  --output "runs/luoshi_hil/runtime-check-$(date +%Y%m%d-%H%M%S)"
```

之后使用第 2 节原采集命令，新建 `luoshi_run` 重试。旧 FR3 数据和 checkpoint 若位于删除目录，安装依赖无法恢复它们；当前珞石入口无需 libfranka/FR3 原生控制程序。不要把旧配置中失效的标定/阈值报告引用当作已恢复的验证证据。

## 14. 误标更正、废弃旧回合、重新记录

离线工具 [review_luoshi_right.py](../scripts/review_luoshi_right.py) 不连接任何设备。每次生成一个**新 buffer 目录**，旧 buffer、原始图像、步骤与 `episode.json` 保留不变。它会重算奖励、终止掩码和三种分流，并在 `curation.json`、回合 commit 的 `reviews` 中记录来源 hash、时间与原因；不能只改原始 JSON 或删掉某一个 pkl。

先列出已提交回合，复制需要处理的 `episode_id`（也就是原始回合目录名）：

```bash
bash scripts/luoshi_python.sh -B scripts/review_luoshi_right.py \
  --buffers "$luoshi_buffers" --list
```

**误按成功/失败键：** 把下面回合 ID 换为列表中的真实值。标签只允许 `success` 或 `failure`。

```bash
luoshi_episode_id="这里填要纠标的回合ID"
luoshi_reviewed="${luoshi_buffers}-review-$(date +%Y%m%d-%H%M%S-%N)"
if bash scripts/luoshi_python.sh -B scripts/review_luoshi_right.py \
  --buffers "$luoshi_buffers" --output "$luoshi_reviewed" \
  --label "${luoshi_episode_id}=failure" --reason "复看录像，先前误按成功键"; then
  luoshi_buffers="$luoshi_reviewed"
fi
```

成功 demo 改失败会从新目录的 `demo_buffer` 移除；失败改成功会按纯人工条件加入。`unlabelled` 超时回合可在核实末帧结果后补标。**`aborted`、缺少终局的 `interrupted`、0 步或损坏数据不能改标为完成回合**，应排除并重采。在线回合纠标会同步更新末步 reward/mask，但不会把它改造成纯人工 demo。误标修复不改变 `task_training_eligible=false`。

**这条不要了，重新采：** 先在新数据版本中排除旧 ID，然后使用新 `luoshi_buffers` 执行第 2/3 节生成新的回合。若只想增加一次尝试、保留旧的失败样本，则无需排除。

```bash
luoshi_episode_id="这里填要排除的旧回合ID"
luoshi_reviewed="${luoshi_buffers}-rerecord-$(date +%Y%m%d-%H%M%S-%N)"
if bash scripts/luoshi_python.sh -B scripts/review_luoshi_right.py \
  --buffers "$luoshi_buffers" --output "$luoshi_reviewed" \
  --exclude "$luoshi_episode_id" --reason "本条作废，重新准备工件后重采"; then
  luoshi_buffers="$luoshi_reviewed"
fi
```

可以重复传 `--exclude` / `--label` 一次处理多条；同一 ID 不能同时排除和纠标。该命令要在采集退出后运行。后续采集、验收和读取都使用新的 `$luoshi_buffers`，**不要再合并旧目录，否则会重新引入已排除/误标数据**。新终端需要重新指定这个新路径；第 1/2 节现在保留已设定的 `luoshi_buffers`。

纠标后按第 8 节验收原始 `$luoshi_run` 配合新的 `$luoshi_buffers`，输出目录换后缀。排除的回合在新 buffer 中验收会明确报“未提交”，这是预期行为。新目录会复制保留回合的 replay 文件，需要足够磁盘空间；原始图片不复制，必须连同原始回合一起备份。`curation.json` 的数量是生成时快照，后续追加后的实时数量以 `commits/` 或 `--list` 为准。

## 15. 删除 runs 后的依赖边界与完整性验收

现在 `scripts/luoshi_python.sh` 会在目标程序启动前检查解释器、vendor、SDK/库搜索路径，拒绝任何依赖 `runs/` 的配置（含软链接指向 runs），不允许通过建一个空目录绕过。输出路径仍然可以使用 `runs/luoshi_hil/`。

不打开鼠标、相机，也不连接机器人，只检查模块、HID 原生符号、已加载动态库、真实 replay 类、ffmpeg 与运动参数：

```bash
bash scripts/luoshi_python.sh -B scripts/check_luoshi_right_runtime.py \
  --output "runs/luoshi_hil/runtime-imports-$(date +%Y%m%d-%H%M%S-%N)"
```

`status=passed` 表示这些离线依赖可用；设备打开/流采集另用第 13 节 `--devices`。缺少环境文件时参考 [runtime.example.env](../configs/luoshi_right/runtime.example.env) 与 [collection.example.env](../configs/luoshi_right/collection.example.env)，填入本机路径和设备配置后保存至 Git 忽略的 `configs/local/`。样例不包含机器人地址和设备序列号。

| 文件/能力 | 删除 runs 的影响 / 当前状态 |
|---|---|
| pyzed / HID 原生库 | 已在 `~/.local/opt/luoshi-runtime/`，当前无需旧 FR3 vendor/deps-root |
| Python / RealSense / SpaceMouse / replay | 来自 hilserl 环境和仓库；自检验证加载来源 |
| xCore SDK 与遥操参考参数 | 仍依赖仓库本机的 `xcore/`，它不在 runs；换机需另装匹配 SDK，参数脚本也需保留 |
| 原始珞石回合、三 buffer、模型权重 | 都是数据产物，删除后需从备份恢复；重装依赖无法恢复 |
| 旧 FR3 / USB 仿真脚本 | 仍可能引用已删除 FR3 原生程序、标定、数据和 checkpoint；本次没有把它们伪装为可运行，也没有将这些引用接回右臂入口 |
| 单右臂学习策略、自动任务打标 | 尚未实现；需先确定实际任务和单右臂输入/动作契约，采集验收后接 BC/SAC actor、奖励/成功判定，再验证学习策略接管与交还 |
| 实机回合 | 仍需现场确认 demo、两次接管、暂停恢复、成功/失败/截断、正常停止下使能；离线通过不替代这些验收 |

本轮方案、修复和验证记录：[10-27-采集流程与依赖排查.md](reports/luoshi/10-27-采集流程与依赖排查.md)。不要把 `runs/` 当作依赖安装目录；它可以清理，但清理前应备份仍要使用的采集数据、buffer、权重和验收证据。

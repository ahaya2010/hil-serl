# 单右臂采集、接管与三份 buffer

2026-10-27。用户已确认：**D405 目前装在左臂，但本轮允许直接使用它作为右臂管线的腕部视觉输入，不以相机改装作为前置条件。** 本轮配置为右臂控制/反馈、当前 D405、ZED Mini；不连接左臂控制器，不伪造夹爪或左臂状态。

总目录：[珞石工作索引](../../luoshi-work-index.md) · [本轮产物根目录](../../../runs/luoshi_hil/right-pipeline-20261027/) · [采集入口](../../../scripts/luoshi_right_hil.py)。

后续速度更新：[与已调通 SpaceMouse 示例逐帧对齐](right-speed-parity-20261027.md)。当前每轴 **100 mm/s、20°/s**；本报告下方历史 shadow 检查使用旧速度契约，原记录不改写。现场新采集使用 `right-live-replay-speed100` 目录。

**已实现真人运行入口；已通过离线与真实传感器 shadow 验证。真人遥操及真人接管尚待现场运行新入口验收。** 本轮 shadow 是真实 D405 / ZED 图像与右臂只读反馈，加自动注入的操作输入；没有发送机器人运动指令，不能称为真人 demo 或真人接管数据。前一阶段的独立 [5 cm action chunk 实机验收](right-action-chunk-20261027.md) 仍然保留，但不替代新入口的真人联合验收。

![真实相机与接管管线画面；shadow、注入输入、无运动指令](../../../runs/luoshi_hil/right-pipeline-20261027/verification-002/pipeline.png)

[查看 2.5 秒管线视频](../../../runs/luoshi_hil/right-pipeline-20261027/verification-002/pipeline.mp4)。画面标有 `SHADOW`、`scripted_fixture`、动作来源和接管编号。

## 实现范围

- 单回合入口 `luoshi_right_hil.py`：`demo` 纯人工模式与 `online` 接管模式；两路图像和 SDK 状态共用主机时间线，机器人只有一个连接所有者。
- [right_control.py](../../../serl_robot_infra/luoshi_env/right_control.py)：沿用已调通示例的 ROS 六轴约定、0.08 连续死区、世界→基座转换和 1 ms 积分。当前每轴平移速度上限 **0.1 m/s**、旋转速度上限 **20°/s**，与用户示例一致；相对启动位姿目标范围 5 cm / 10°。读取实际 TCP，不自动回默认姿态，不修改负载/工具标定。
- 人工接管锁存；鼠标回中不会自动交还，只有显式 `p` 才交还。空格暂停保持，不会因旋钮仍偏离中心在下一帧自行恢复；按 `t` 恢复人工。切换 epoch 时丢弃剩余占位 policy chunk，并以当前反馈重新锚定目标，避免追赶上一个来源的旧目标。
- 当前 policy 是明确标注的 **`zero_hold_stub`**，每个逻辑 chunk 10 点、20 Hz，全部保持；没有加载 BC/SAC 模型。它用于检查接管与数据归属。正常 human 模式不需要一直按住鼠标按钮，与用户现有遥操习惯一致。
- [right_pipeline.py](../../../serl_robot_infra/luoshi_env/right_pipeline.py)：逐步原子 NPZ、回合终局、动作来源与时间检查、三份 buffer 的原子配对提交、离线恢复。保存策略占位提议、实际提交命令、SDK 回调派发标记、实际反馈和原始鼠标输入。
- 实时回调不读 USB、不读相机、不写文件；相机各自独立进程，回合写盘在工作线程；150 ms 反馈/父进程/命令超时与 20 ms 回调间隔检查会停止控制。实际位置跟踪 >10 mm、姿态跟踪 >2°、关节速度 >0.25 rad/s 或实际平移超出 6 cm 会中止。它们是诊断边界，不能替代控制器急停/现场空间检查。

数据契约为 **`luoshi-right-hil-v1`**，六维归一化速度 action；state 为实际 q7、dq7、TCP xyz3 与旋转矩阵前两列6，共 23 维。`wrist` 与 `scene` 是两路 128×128 RGB，保留完整原图、D405 depth 及相机 SDK 内参。D405 `physical_mount=left_arm` 与用户授权用途写在 contract 中。现有十二动作双臂模型及 `table_fixed_left` 数据契约不混入本入口。

时间是主机接收/可用时间，不是硬件曝光同步；相机原始时间戳另存。帧必须在观测截止前存盘并到达父进程；下一状态必须在命令派发后收到。live 的派发标记表示 SDK 实时回调已返回该命令，不冒充控制器逐点确认或外部位置计量。

## 三份 buffer 的规则

| 目录 | 内容 | 终局与图像处理 |
|---|---|---|
| `buffer/` | 所有已完成、可校验的 transition，包含人工、保持策略、接管、失败与有效截断片段 | 保留完整来源/回合 ID/step/epoch |
| `demo_buffer/` | `demo` 模式且成功结束的纯人工回合，包括人工暂停产生的零动作 | 失败或中止的示教保留在完整 buffer，不作为初始成功示教 |
| `intervention_buffer/` | `online` 模式中 `action_source=human` 且 `takeover_id>0` 的片段 | 每条保留自己的真实 `next_observations`，存储用 `dones=True` 防止图像高效 replay 跨片段串接；实际终局另存在 infos |
| `commits/` | 同一回合三份文件的数量、hash、原始步骤 hash 和契约 | 三份文件全部落盘后才发布提交标记；恢复只读取这些标记，不 glob 拼接孤立 pickle |

每回合的终局由操作者 `y/f` 标注；动作来源、接管 ID、epoch、回合边界和超时截断自动记录。**没有把自动成功分类器接入本次流程。** `success/failure` 最后一步为 terminated、mask=0；超时/中止/缺失终局标记为 truncated、mask=1、reward=0，保留 bootstrap 语义，不虚构成功。未完成的最后一个动作若缺少后续有效观测，不补造 transition。

当前 task 是 `single_right_pipeline_validation`，`task_training_eligible=false` 表示这些不是工业插拔任务数据。shadow/synthetic 默认被真实数据读取入口拒绝，只有显式 `allow_diagnostic` 才可载入做管线测试。live 的真实操作 provenance 与它们分开，不能混同一 buffer 契约。

## 已完成的检查

| 阶段 | 结果与证据 |
|---|---|
| 离线正常在线回合 | [synthetic-online-001/report.json](../../../runs/luoshi_hil/right-pipeline-20261027/synthetic-online-001/report.json)：50 条完整、20 条接管，两次接管/交还 |
| 实机传感器 shadow 在线 | [shadow-online-001/report.json](../../../runs/luoshi_hil/right-pipeline-20261027/shadow-online-001/report.json)：50 条完整、20 条接管测试记录，未使能/运动 |
| 实机传感器 shadow 示教模式 | [shadow-demo-001/report.json](../../../runs/luoshi_hil/right-pipeline-20261027/shadow-demo-001/report.json)：50 条示教模式测试记录，未使能/运动 |
| 两份 shadow 回合合并 | [shadow-replay](../../../runs/luoshi_hil/right-pipeline-20261027/shadow-replay/)：**buffer=100、demo_buffer=50、intervention_buffer=20**；全部输入为 `scripted_fixture` |
| 真正 HIL-SERL replay 重载 | [verification-002/verification.json](../../../runs/luoshi_hil/right-pipeline-20261027/verification-002/verification.json)：新进程载入 `MemoryEfficientReplayBufferDataStore`，三份 buffer 的全部动作、state、reward/mask/done、前后图像逐值一致；两个不连续接管片段未串图 |
| 原始数据追溯 | 50 条在线步骤的命令与机器人原始日志一致；102 个引用图像与训练尺寸图像重算一致；保存 [图像 hash](../../../runs/luoshi_hil/right-pipeline-20261027/verification-002/referenced-camera-sha256.json) |
| 中止 / 超时 | [synthetic-abort-001](../../../runs/luoshi_hil/right-pipeline-20261027/synthetic-abort-001/report.json) / [synthetic-timeout-001](../../../runs/luoshi_hil/right-pipeline-20261027/synthetic-timeout-001/report.json)：分别 50 / 30 条；最后一步 done=true、truncated=true、mask=1、reward=0 |
| 最终导出实现端到端 | [final-synthetic-demo](../../../runs/luoshi_hil/right-pipeline-20261027/final-synthetic-demo/report.json)：50 条成功示教模式测试记录，最终原子导出可读 |
| 离线回归 | [24 项采集/单臂管线测试](../../../runs/luoshi_hil/right-pipeline-20261027/right-regression.log) + [10 项 action chunk 回归](../../../runs/luoshi_hil/right-pipeline-20261027/chunk-regression.log)，共 **34 项通过** |
| CLI 与原目录保护 | [CLI 拒绝检查](../../../runs/luoshi_hil/right-pipeline-20261027/cli-checks.json)；[xcore-after.json](../../../runs/luoshi_hil/right-pipeline-20261027/xcore-after.json)：原有 303 个文件不变、无新增 |

回归覆盖控制源切换、旧 chunk 丢弃、暂停锁存、归一化动作、世界旋转映射、callback/反馈超时、范围限制、拒绝覆盖未派发命令、三 buffer 路由、截断、重复提交、hash 损坏和提交标记发布前模拟断电后的重试。初次 replay 验收因仓库不支持 `sample(indx=...)` 而报错，保留在 `verification-001`；已改为向原生 sampler 提供确定性索引抽样，再逐条比较全部原始记录，最终 `verification-002` 通过，没有修改既有 replay 实现。

## 现场执行：先人工示教，再接管

先退出目标右臂的旧控制会话，保留现场停止手段。新程序使用当前姿态作为起点，**会使能并控制右臂**，不自动复位。D405 继续留在左臂即可。两路相机准备后 60 秒内按 `s` 开始；一条回合结束后自动停止、下使能、导出并退出。每次用新输出目录。

仓库根目录，沿用此前已确认的私有 `LUOSHI_CHUNK_HOST`（右臂）与 `LUOSHI_CHUNK_LOCAL_HOST`（本机）环境变量；地址不写进受版本控制的文件。

```bash
export LUOSHI_PYTHON=/home/operator/miniforge3/envs/hilserl/bin/python
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

# 1. 人工示教：s 开始，轻动 SpaceMouse，y 标记本轮验证成功并保存。
bash scripts/luoshi_python.sh -B scripts/luoshi_right_hil.py \
  --backend live --execute --mode demo --seconds 120 \
  --buffers runs/luoshi_hil/right-live-replay-speed100 \
  --output "runs/luoshi_hil/right-live-demo-$(date +%Y%m%d-%H%M%S)"

# 2. 接管：s 开始，p 进入保持策略；轻动鼠标/t 接管；回中后 p 交还；y 保存。
bash scripts/luoshi_python.sh -B scripts/luoshi_right_hil.py \
  --backend live --execute --mode online --seconds 120 \
  --buffers runs/luoshi_hil/right-live-replay-speed100 \
  --output "runs/luoshi_hil/right-live-online-$(date +%Y%m%d-%H%M%S)"
```

| 按键/动作 | 行为 |
|---|---|
| `s` | 相机就绪后开始本回合；live 此时准备并使能右臂 |
| 鼠标轻动 / `t` | 切为人工接管；demo 从一开始就是人工 |
| 鼠标回中，再按 `p` | online 交还保持策略；demo 忽略 `p` |
| 空格 | 锁存保持；`t` 恢复人工，online 可回中后 `p` 交还 |
| `y` / `f` | 成功 / 失败终局，停止并保存 |
| `x` | 截断并保存已有有效步骤 |
| `q` / Ctrl+C | 停止退出；已提交步骤可保存或恢复，不补造尾部动作 |

当前按 `y` 标记的是本次**管线验证回合**成功，不是声称完成了实际插入。不要与旧脚本同时控制同一右臂；程序中的互斥锁只覆盖使用这套入口的会话。

若希望先用真实鼠标、真实相机/状态检查按键和落盘，但暂时不运动，将命令中的 `--backend live --execute` 换成 `--backend shadow`，并使用单独的 shadow buffer 目录；仍按上述顺序操作。**不要加 `--scripted`**，该参数是自动注入测试输入；live 模式也会拒绝它。

## 验收和中断恢复命令

```bash
# 替换为实际产生的回合目录和新验收输出目录；live 不需要 --allow-diagnostic。
bash scripts/luoshi_python.sh -B scripts/verify_luoshi_right_hil.py \
  --run runs/luoshi_hil/right-live-online-YYYYMMDD-HHMMSS \
  --buffers runs/luoshi_hil/right-live-replay-speed100 \
  --output runs/luoshi_hil/right-live-verification-new

# 完全离线：程序中断后，从已原子写入的 step 文件恢复至新 buffer 目录。
# 缺少 episode.json 会标为 interrupted/truncated；不会恢复成成功示教。
bash scripts/luoshi_python.sh -B -m luoshi_env.right_pipeline \
  --episode runs/luoshi_hil/right-live-online-YYYYMMDD-HHMMSS/episode \
  --buffers runs/luoshi_hil/right-live-recovered-new
```

原始文件位于 `<run>/right_wrist`（逻辑通道名）、`scene`、`robot`、`episode/step-*.npz`；终局为 `episode/episode.json`；执行及清理状态见 `report.json` 和 `robot/report.json`。buffer 路径由 `--buffers` 决定，不传时为 `<run>/replay`。原始两路无损图像开销较大，沿用前一阶段约 2 GiB / 15 秒的量级；先做短回合验收。

## 接下来优先做什么

1. **现场各跑一条 demo 与 online 接管回合。** 核对实际右臂方向、回中保持、t/p/空格切换、y/f/x 终局；用离线验收器核对真实命令/反馈及三份 buffer。此项尚未由本轮自动执行。
2. **连续 10 条短回合及一次中断恢复。** 确认真人输入与 buffer 计数对应，接管片段没有旧 policy 动作残留；再做十分钟稳定性检查。
3. **接入真实任务 policy 和 learner。** 本轮提供 HIL-SERL buffer 可读性，尚未把单臂 6 动作/23 状态契约接入既有十二动作 actor/learner。为真实插拔建立独立任务身份、终局标签和训练配置，再完成更新→新权重→rollout→真人接管闭环。保持占位策略和当前诊断记录不能作为插拔效果或新 checkpoint 成绩。

本轮没有训练新模型，也没有新增 checkpoint；没有改动 `xcore` 的任何原有文件。

# P5 MuJoCo 在线 RLPD 与恢复验收

2026-09-23：**P5 工程验收通过。** 两个独立进程完成 10,000 条 MuJoCo 环境 transition、1,000 次 learner 外层循环（2,000 次优化器更新），持续交错采样、更新和参数同步；正常停止/续跑以及进程中断恢复均有实测记录。P6 真人接管、P7 自主策略评估尚未开始。

## P0～P4 已完成的基础

| 阶段 | 已完成内容 |
| --- | --- |
| P0 | Python 3.10 / Blackwell GPU 本机环境；BC、SAC、分类器更新/恢复；1000 步 Mock 双进程与协议验收 |
| P1 | 原生 MuJoCo FR3、预夹持圆柱 peg、开放孔腔、力矩阻抗控制、真实接触与双相机；无头/窗口验证 |
| P2 | 统一 19 维状态 / 6 维动作契约；成功保持、过力、几何、卡滞、越界、超时规则及反例 |
| P3 | 100 个独立 episode（60 成功、40 失败），13,055 条 transition；episode 切分、数据审计、图像时序和物理回放 |
| P4 | 修复 BC 后独立 50/50 成功；奖励模型在新 200 回合精确率 99.49%、召回率 98.50%，脚本独立测试 100%/100% |

各阶段证据：[P0](../p0-20260920/README.md)、[P1](../p1-20260920/README.md)、[P2](../p2-20260920/README.md)、[P3](../p3-20260920/README.md)、[P4 修复](../p4-fix-20260920/README.md)。这些是固定工装的仿真工程结果，尚不构成真实机器人或完整论文复现结论。

## 正式在线验收结果

| 检查 | 实测 |
| --- | --- |
| 实际环境数据 | 10,000 条；496,835 个 1 ms MuJoCo 子步 |
| 更新 | 1,000 次外层循环；state.step=2,000；每轮 critic-only + critic/actor/temperature 联合更新 |
| actor 工作时长 | 408.74 s，其中动作推理/物理步进累计 305.40 s |
| learner 工作时长 | 421.62 s，其中采样/更新/同步等待 GPU 完成的累计更新计算 68.80 s |
| 首次至末次真实更新 | 327.42 s，超过 300 s；每次更新都有时间戳和当时已确认数据量 |
| 参数同步 | actor 收到并校验 49 个广播；实际 transition 应用的策略版本见 audit.json |
| 实际参数变化 | 首次更新 max delta=0.00082373619；全程 max delta=0.40443611；逐次指标均有限 |
| 自动专家纠正 | 4,861 条进入 online 与 demo；5,139 条自主动作只进入 online |
| 数据/图像审计 | 全量序号、标签、实际动作、掩码、跨步帧连续性通过；实际 learner replay 抽样 online 64 + demo 64 条逐字段匹配 |
| 保存与恢复 | 每个已确认边界完整状态往返相等；最终模型在新进程继续更新、正常续跑与故障恢复均通过 |
| 回归 | 4 项在线预算/恢复哈希测试 + 11 项契约测试 + 12 项插入规则测试，通过；compileall、Shell 语法、git diff --check 通过 |

![在线采样、训练与参数同步](online-training.png)

进程和 JIT 初始化时间记录在编排器总耗时中；上表角色工作时长来自模型构建后各角色的运行区间，因此是进程存活时长的下界。更新累计时间包含同步等待实际 GPU 完成，不用异步提交时间冒充训练耗时。5 分钟门槛依据更新覆盖与持续采样共同检查，未在更新结束后空等补足时长。

最后 1,000 次循环使用总共 32,000 个训练样本位置，demo/online 各 16,000（允许 replay 重采样）；本轮累计 online 重用比为 1.6 次/环境 transition。这是实际起步预算，不是严格每个采样步固定更新次数的同步算法。

## 实现与配置

通过原 `examples/train_rlpd.py --actor/--learner` 入口的显式 `--sim_run_config` 分支执行；复用已有 SAC agent、Agentlace、memory-efficient replay 与 50/50 RLPD batch。`sim_online.py` 负责本地物理环境的协调和记录，原其他实验入口继续使用原流程。learner 只创建 spec-only 环境；MuJoCo 物理步进和双路 128×128 RGB 渲染在 actor 中完成，无 Mock HTTP 层。

使用显式 oracle 奖励、新初始化 SAC、P3 train 的 4,645 条成功示范；未将 BC 权重恢复成 SAC。编码器为 resnet-pretrained，固定夹爪，batch 16，两个 replay 容量各 20,000，training_starts=1,000，cta_ratio=2，正常更新广播间隔 50 次外层循环。当前 P5 launcher 仅实现 oracle 分支，P4 合格奖励模型未用于本轮在线训练。

learner 依据服务器已确认的环境 transition 数逐步释放更新额度。actor 使用固定 reset seed 序列（起点 1901000000）和独立采样 RNG；每个 episode 实际 seed 都有记录。启动时检查与现有数据采集、预检、预留和 P4 评估 seed 不重叠。

自动专家纠正每三个 reset episode 启用一个整回合，其余回合使用当前 SAC 随机策略。脚本可见任务真值几何，策略只见公开 RGB/状态。每条记录包含提出动作、实际执行动作、纠正标志、策略版本/参数哈希、物理终止、时间戳与子步数。非连续纠正副本使用 dones=True 隔离 replay 图像，相应 masks 保持真实物理 bootstrap 语义。

## 任务表现与边界

本轮自动专家控制的结束回合 46 个，其中物理成功 40 个；自主执行结束回合 90 个，其中物理成功 0 个。两组均含显式检查点截断（分别 6 / 4 个），不能把混合训练回合成功率作为独立 SAC 成功率。详细终止原因：`{'success': 40, 'force_limit': 74, 'running': 10, 'time_limit': 7, 'invalid_geometry': 5}`。

峰值接触力 72.6802 N。全部 10,000 条 transition 均执行了物理子步，所有过力、非法几何和超时失败均保留在统计与 replay 中。10 N 是逐个 1 ms 子步检查的终止触发阈值，并非峰值力硬限幅，随机策略首次接触可能超过该阈值后才被检测并停止；这些过力全部按失败记录。物理成功/失败规则未改变。P5 证明采样—更新—同步—保存的软件闭环，尚不能宣称 SAC 达到 P7 的 ≥80% 自主成功目标。

## 正常停止与故障恢复

actor 每 1,000 条 transition 和最终尾部设置检查点边界。边界步是显式外部截断，保留非物理终止时的 mask=1，然后按新 episode reset。actor 暂停运动并等待两路上传确认，原子写 replay chunk；learner 完成对应采样进度的更新，保存参数、target 参数、优化器、模型 RNG，再原子发布 commit。commit 关联 replay 哈希、两路游标、actor/replay RNG、下一个 episode seed 和 checkpoint。正常预算退出保存尾部且关闭两个进程。

- 正式运行结束于 10,000 条 / 外层 1,000 / state.step 2,000。`normal-resume-001` 在新进程恢复该完整状态，再新增 200 条、20 次外层，达到累计 10200 条 / state.step=2040；首步参数变化 0.0012330047。全量序号和实际 buffer 图像审计通过。
- 独立故障注入：`interruption-001` 在已观察到 400 条时 SIGKILL actor，持久化 commit 仍为 300。`recovery-001` 从该 commit 恢复，新增 300 条 / 30 次外层，达到累计 600 条 / state.step=100；首步参数变化 0.00059355516。完整恢复状态 SHA256 与父 commit 一致，128 条 replay 样本核对通过。

故障后丢弃最后持久化 commit 之后的工作；故障测试中至少 100 条已上传数据尚未提交，不能宣称全部恢复。未实现持久化发送队列或任意时刻的分布式原子恢复，不恢复半个物理 episode，也不承诺与未中断运行逐位一致。恢复必须使用新 run id，父 checkpoint 和 replay 文件需保留。

## 产物与复现

本报告目录保存 [正式运行摘要](acceptance.json)、[全量审计](audit.json)、[正常续跑](normal-resume.json)、[故障记录](interruption.json)、[故障恢复](recovery.json)与测试日志。完整原始记录在仓库根下：

- `runs/p5/acceptance-001/`：actor/learner 日志、每次更新与广播、episode seed、原始 replay chunks、全部 checkpoints、最终 commit。
- `runs/p5/normal-resume-001/`：正式 checkpoint 的独立进程续跑及 audit。
- `runs/p5/preflight-001/`、`interruption-001/`、`recovery-001/`：小规模预检和故障恢复证据。
- 正式 checkpoint：`runs/p5/acceptance-001/checkpoints/step_00002000`，state SHA256 `da87ff558c0dad4880e2b9ee51b302ca1f410bbe7649cf5c39135493e8129f4b`。
- `runs/p5/source-snapshot.tar.gz`、`source-manifest.json`：源文件/配置/报告快照及哈希，大数据与权重按上述路径单独保留。

```bash
HILSERL_PYTHON="$HOME/miniforge3/envs/hilserl/bin/python" \
  bash scripts/reproduce_sim.sh --phase rl-smoke --exp-name nubelax_sim \
  --demo-path runs/p3/data-001/bc_train.pkl --reward-mode oracle \
  --intervention scripted --reset-seed-base 1901000000 \
  --actor-steps 10000 --learner-iterations 1000 --min-wall-seconds 300 \
  --run-dir runs/p5/new-smoke
python scripts/audit_sim_online.py --run-dir runs/p5/new-smoke
```

恢复命令与语义见 [训练说明](../../../simulation-training.md#p5mujoco-在线-rlpd-与恢复)。本次完成 P5 后停止，没有开始 P6、P7 或连接真机。

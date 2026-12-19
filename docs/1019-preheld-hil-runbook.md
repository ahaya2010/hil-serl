# 预夹持插入 / 拔出：现场操作与实施计划

本流程对应 2026-10-18 确认的首版范围：人工先夹住插头；分别学习 **insert 插入** 和 **unplug 拔出**。回合内保持夹爪，不学习抓取、松爪或插拔交替的长任务。FR3 复用现有原生异步控制桥；3D 鼠标、两台腕部 RealSense、全局 ZED、夹爪实测反馈统一接入新环境。

入口是 `scripts/hil_preheld.py`。算法继续使用工程的 `examples/train_rlpd.py`：SAC、双 replay buffer、50/50 采样、actor/learner 参数同步。新增部分负责现场操作、人工奖励、对齐、持久化和任务一致性。原来的 `fr3_teleop.sh` 是空中验收入口，夹爪固定、按钮含义也不同；正式示范使用本文入口。

## 1. 实施顺序与完成标准

| 阶段 | 具体工作 | 完成标准 |
|---|---|---|
| 软件准备 | 合成数据采集、接管/交还、标签、导出、BC/SAC 演练 | `verify_hil_preheld.py --training` 完成；只证明软件闭环 |
| 真机配置 | 修复负载重力补偿，确认 TCP/力坐标、相机 serial/ROI、夹爪参数、插拔范围与控制限值 | 本地配置检查通过；不能沿用“仅空中”的状态当作接触验收 |
| 一条采集试跑 | 人工开始、移动、保持、结束、成功标记、手动复位 | 图像与动作方向正确；`inspect` 通过；停止后无自动动作 |
| 初始示范 | 固定任务、固定工装，采集不同合法起始偏差的成功轨迹 | 首批至少 30 条成功，推荐 40 条；失败也保留原始记录 |
| 首版训练 | 导出数据、启动 learner，再启动 actor；初期多用人工执行 | learner 有有限数值更新，checkpoint 存在；上传数量和人工片段合理 |
| HIL 改进 | policy → 人工纠正 → policy，可多次切换 | 人工片段同时入两个 buffer；失败在线回合也保留 |
| 独立评估 | 冻结一个 checkpoint，在未用于挑模型的起始位置做 20 次，再扩至 50 次 | 单独统计自主成功、接管成功、失败/中止、接管比例 |
| 拔出任务 | 单独配置、数据集、run 目录，从已插入状态开始 | 重复上面步骤；不与插入混入同一任务 |

计划中的首次现场顺序：先采 1 条并检查，再采 5 条检查稳定性，然后补到 30–40 条。首轮 HIL 以 10–20 回合为一组，检查失败原因后再继续；不预设“训练几小时必定成功”。

## 2. 环境与本地配置

从仓库根目录执行。训练使用 `hilserl` Python 3.10；本机的 `fr3_usb_python.sh` 同时加入现有 libfranka、ZED、pylibfranka 路径。

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate hilserl
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

新部署可生成本地配置；已存在时命令拒绝覆盖。当前工作区已准备对应草稿时，直接编辑它们。

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py init \
  --task insert --acquisition configs/local/fr3_usb_acquisition.json \
  --output configs/local/hil_insert.json

bash scripts/fr3_usb_python.sh scripts/hil_preheld.py init \
  --task unplug --acquisition configs/local/fr3_usb_acquisition.json \
  --output configs/local/hil_unplug.json
```

配置中的相对路径相对于 **该配置文件所在目录**。配置、机器人地址和标定数据放在忽略的 `configs/local/`；数据放在忽略的 `runs/`。

需要填实测值的字段：

- `cameras.wrist_1.serial`、`wrist_2.serial`、`side_policy.serial`：三台设备固定对应关系。两个腕部使用 RealSense，全球观察相机使用 ZED 左 RGB。交换相机也视为新任务契约。
- `EE_T_TCP`：16 个按列存储的数；`wrench_bias_K`：K 系六维偏置；`calibration_id`：本次工具/工装标定版本。软件去偏不代替重力补偿修复。
- `rois`：按相机名配置原图像素裁剪 `[x0,y0,x1,y1]`，右/下边界不包含。空字典表示整幅图缩放到 128×128；首条记录要确认插头和孔口在有效像素中。
- `gripper`：开口、预夹持宽度、速度、抓持力、容差。使用安装后的实际参数；不自动 homing，不猜测夹爪力。
- `limits_path`：指向插拔工位的原生控制配置。字段格式见 `configs/fr3_usb_insert/limits.example.json`；需包含正确的负载读回值、TCP、固定工作空间、关节和外力/力矩范围。保持底层守卫，不用扩大阈值绕过重力问题。
- `calibration_status` 在现场核实后设为 `reviewed_insertion`；原生 limits 的 `reviewed` 也需与实测配置相符。模板默认不允许运动。

鼠标当前默认沿用本机已确认的物理映射：`hold_button_index=1` 是左键，`stop_button_index=0` 是右键。不同鼠标若相反，先修改这两个索引，不凭显示位置推测 HID 编号。

```bash
# 只校验文件、空间和任务契约，不连接机器人或相机。
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py check \
  --config configs/local/hil_insert.json
```

机器人地址沿用本机已保存文件，或者在 shell 中设置 `FR3_ROBOT_HOST`。不要把地址写进提交的配置模板：

```bash
IFS= read -r FR3_ROBOT_HOST < configs/local/fr3_usb_host.txt
export FR3_ROBOT_HOST
```

## 3. 按键表：采集、在线训练、评估保持一致

终端需要保持焦点；键盘无需回车。3D 鼠标不是键盘。关闭输入终端会结束会话。

| 输入 | 行为 |
|---|---|
| `s` | 在 READY 状态开始一条新回合并自动记录；collect/online 从人工模式开始，evaluate 从策略模式开始 |
| `r` | 回合外进入手动复位；再次 `r` 退出复位。复位运动不进入训练数据 |
| `c` | 回合外闭合并按配置抓持插头；等待动作完成 |
| `o` | 回合外打开夹爪；等待完成。回合内 c/o 不执行 |
| 鼠标左键按住 + 推拉/扭动 | 人工六轴遥操作；若正在 policy 执行，自动接管 |
| 松开鼠标左键 | 人工模式下保持；**不会自动交还策略** |
| `t` | 锁定人工接管；再按住鼠标左键移动 |
| 空格 | 切到人工并发零增量保持 |
| `p` | 显式交还策略；要求左键松开、旋钮回中。纯 collect 模式忽略 p |
| `y` | 成功：停止增量动作，获取终止观测，停止控制会话并保存成功标签 |
| `f` | 失败：停止并保存失败标签 |
| `x` / `q` | 废弃当前未完成回合并退出；已保存回合保留。READY 下 q 正常退出 |
| 鼠标右键 / Ctrl-C | 中止会话；当前回合标为 aborted，已提交数据保留 |

软件停止不代替现场急停。初始化时需要观察到一次真实的左键释放；如果提示 release-to-arm，先松键再按住。接管后的零动作也记录为人工 transition，它表达“在这个状态保持”。

## 4. 采集一条插入示范

首条只采一次：

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py collect \
  --config configs/local/hil_insert.json --episodes 1 --execute
```

1. 等待相机、鼠标、夹爪反馈初始化后出现 READY。此时尚未启动机械臂控制会话。
2. 用 `o` / `c` 准备预夹持。夹爪运动完成前不开始回合；回合内始终保持夹持。
3. 需要摆起点时按 `r`，先松左键，再按住左键移动；再次按 `r` 结束复位。没有自动回零、自动找孔或自动拔出。
4. 按 `s` 开始。终端出现 RECORDING 和独立 episode 路径。
5. 按住鼠标左键操作，松键保持。完成插入后按 `y`；插偏、卡住、掉落或无法继续时按 `f`。要中止并排查使用右键或 Ctrl-C。
6. 终端出现 `SAVED success/failure` 后，这条数据才完成。使用多回合采集时回到 READY，人工复位后再 `s`。

默认每条最多 **2 分钟（120 秒）、2400 个 transition、20 Hz**，对应配置 `max_episode_seconds=120`。可随时按 `y` 成功结束并保存，或按 `f` 失败结束并保存，无需录满 2 分钟；`x` / `q` 废弃当前未完成回合并退出。达到时长或步数上限后会停止控制，再等你按 y/f，避免把“超时”自动当作已标注失败。回合开始前的摆放、夹爪操作与复位，以及停止后等待标注的时间，不计入这 2 分钟。采集、在线 rollout 和评估使用同一配置上限。

时长是任务契约的一部分；若已有旧上限采集的数据或模型，请另建数据/模型版本，不要修改历史记录或把不同时间上限的任务悄悄合并。速度、工装范围、TCP、相机裁剪改变后也重新建立数据/模型版本。

成功标准在整个批次内固定：插头达到规定插深/机械止挡，方向正确，未脱夹；若任务要求电气连通，则必须据实确认连通。只到孔口、部分插入、人工判断不清都不标成功。拔出任务要求插头完全离开连接器且仍由夹爪持有。标签 y/f 是人对物理结果的判断，不由程序凭时长推断。

## 5. 保存、对齐与检查

每条数据目录如下：

```text
runs/hil_preheld/insert/episodes/insert-时间-唯一ID/
  session.json       任务/相机/控制配置、契约哈希、数据来源、采集模式
  step-000000.npz    obs、实际发送动作、next_obs、时间戳、控制来源
  step-000001.npz
  ...
  episode.json       success / failure / aborted、步数、结束原因
  native.log         原生后端启动/停止与故障诊断
```

每步独立写临时文件、fsync 后原子提交；有界写队列避免把磁盘写入放进控制过程。队列满/写失败会中止，不静默丢帧。缺少 `episode.json` 或 outcome=aborted 的目录是恢复诊断材料，不能自动导出为成功 demo。

默认保存三路训练 RGB、前后观测、机械臂原始状态字段、夹爪实测宽度/是否抓住、鼠标按钮/来源、策略版本和后端指令回执。`state` 为 `(1,19)`：位置3、欧拉角3、速度6、力3、力矩3、夹爪宽度1；图像为 RGB uint8 `(1,128,128,3)`。动作是基坐标系六维归一化输入，交给同一个原生 IK/速度/限位适配器。回执中的 Jacobian 投影 `effective_action` 只作诊断，不当作再次送入 IK 的动作标签。

数据对齐规则：

- 20 Hz 决策使用同一台主机的 monotonic 时间；先观测、后下发动作、确认回执、再取下一观测。
- 机器人约 100 Hz、摄像头约 30 FPS 独立采集；每次选决策时刻之前最新且有机器人状态前后包围的图像。保留原设备时间/帧号与主机接收时间，不把不同设备时钟直接相减。
- 默认机器人状态年龄 ≤25 ms、图像年龄 ≤80 ms、三相机接收时间差 ≤40 ms、状态插值间隙 ≤30 ms；夹爪独立反馈年龄 ≤150 ms。
- 记录重复使用图像的标志、相机时刻处的状态插值和原始状态；明确这只是**接收时刻对齐，不是硬件曝光同步**。不伪造同步帧。
- transition 间隔需在 35–75 ms；推理/输入处理超过一个 50 ms 周期就停止检查。异常时间间隔不作为正常 20 Hz 数据导出。

`save_raw=false` 默认不保存全分辨率 RGB/depth；开启后额外保存选中帧的原始 RGB 和腕部深度。默认训练对可见光三视角使用相同配置。两套前后训练图像约 0.3 MB/transition，20 Hz 约 6 MB/s；录满 120 秒一条约 720 MB 加元数据，40 条均录满约 29 GB，实际随回合长度变化。原始图像会明显增加空间占用，剩余空间低于 2 GB 会停止。

检查一条实际目录：

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py inspect \
  runs/hil_preheld/insert/episodes/实际的回合目录 \
  --preview runs/hil_preheld/insert/first-demo-preview.png

# 统计累计成功、失败、中止，区分采集和在线模式。
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py summary \
  --episodes-dir runs/hil_preheld/insert/episodes
```

检查器验证完整标签、三视角 shape、前后观测连续、时间因果、指令序号/回执与动作一致。合成数据默认拒绝；诊断数据必须显式 `--allow-synthetic`，不会和真机数据混合。

## 6. 收集多少条、如何划分

HIL-SERL 论文使用少量初始 demo，通常 20–30 条，然后通过在线交互和人工接管改进。见 [官方论文](https://hil-serl.github.io/static/hil-serl-paper.pdf) 与 [官方工程](https://github.com/rail-berkeley/hil-serl)。本工位采用下面的起步预算，并不保证这个数量就能稳定插入：

- 最小首批 **30 条成功**：20 train + 5 validation + 5 test。
- 推荐首批 **40 条成功**：30 train + 5 validation + 5 test。
- 在固定工装允许的范围覆盖平移偏差、少量姿态偏差、接近路径；不要只重复同一起点。失败原始记录保留；初始 demo 导出默认只取完整成功纯人工轨迹。
- BC 验证按**完整回合**划分，避免同条轨迹的相邻帧同时进入 train/validation。test 文件不用于选 checkpoint；最终自主评估还需要新物理试次。

```bash
# 目标是新增40条成功；失败不计入目标数。
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py collect \
  --config configs/local/hil_insert.json --successes 40 --execute

# 数据集目录必须是新目录；不会覆盖旧版本。
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py export \
  --episodes-dir runs/hil_preheld/insert/episodes \
  --output runs/hil_preheld/insert/dataset-v1
```

输出 `train.pkl`、`validation.pkl`、`test.pkl` 和 `manifest.json`，记录回合ID、哈希、任务契约和跳过原因。不要把自己的在线纠正片段混进最初的 BC 验证集。

## 7. 首版 HIL-SERL 训练与 rollout

推荐主线直接用 initial demos 启动现有 RLPD/HIL-SERL。它不是先把 demo 完整训练到收敛才启动机器人：learner 等在线 buffer 收集到足够数据，之后从 online/demo 各采一半训练。**初次策略尚未学会任务，actor 每条从人工模式开始**。前几条可以全程人工完成，为 learner 提供在线数据；检查参数已经更新后，再在你选择的状态按 p 交还。

终端 A：

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py learner \
  --config configs/local/hil_insert.json \
  --dataset runs/hil_preheld/insert/dataset-v1 \
  --run-dir runs/hil_preheld/insert/rl-v1
```

终端 B（同一配置和 run 目录；设置了 FR3_ROBOT_HOST）：

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py actor \
  --config configs/local/hil_insert.json \
  --dataset runs/hil_preheld/insert/dataset-v1 \
  --run-dir runs/hil_preheld/insert/rl-v1 --execute
```

默认关闭远端 W&B 上传。两个进程可在本机 GPU 上运行，预分配已关闭；跨机使用 `--learner-host` 和对应端口，并在两台机器准备同一任务契约/数据清单。跨机路径可以不同，任务内容哈希必须一致。

learner 会先预编译真实训练批次，再开放连接；actor 会先预热与环境相同的观测容器、随机数布局，再允许开始回合。首次启动等待几十秒或更长编译时间是正常的，此时不要把连接重试误判为机器人故障；编译不会被安排在首次机器人动作之后。

一次在线回合：`s → 人工模式 → p 交给 policy → 左键/t 接管 → 人工纠正 → 松键回中 → p → … → y/f`。松手只是保持，不会自行恢复策略。交还后使用纠正后的当前观测重新计算动作，接管不会重置回合。

| 内容 | Online replay | Demo replay |
|---|---|---|
| 初始 train.pkl 成功示范 | 初始默认不加载 | 加载 |
| 在线 policy transition | 全部加入 | 不加入 |
| 在线人工 transition，包括保持 | 全部加入 | 同时加入 |
| 失败在线回合 | 全部保留，奖励0 | 其中人工片段仍加入 |
| 人工复位/准备夹爪/aborted 原始档案 | 不作为完整训练回合导出 | 不作为初始成功示范导出 |

一个已中止在线回合中、故障前已经返回给 actor 的有效 transition 仍可能保留在在线缓存；它们没有成功奖励。退出时标记存储边界，避免重启后拼接图像。故障发生中的未确认动作不生成有效 transition。

逐步奖励默认为0，最后一步成功为1，失败为0；本版把人工结束/超时后标注视为有限时长任务的终止，最后 mask=0。标签在最后一条 transition 返回 actor **之前**完成，不需要事后回填已上传的奖励。接管片段的 `dones=True` 用于让 memory-efficient replay 保留各片段独立的 next frame；原来的 Bellman `masks` 不因抽取片段而改变。

为避免网络/磁盘阻塞触发机械臂看门狗，新环境在回合内逐步本地记录，**回合停止后**再上传该回合和保存 actor buffer；learner 仍异步训练历史数据。新参数也在回合边界应用。同一回合内每次交还都使用该回合的策略版本；不是每50 ms都换一次权重。故障/队列满不会无限继续运动。

模型与继续训练：

- 默认每500 learner循环保存 checkpoint，最终正常跑完也保存；`rl-v1/buffer/` 是在线缓存档案，`demo_buffer/` 是人工纠正档案，原始 journal 仍在 episodes 目录。
- 回合结束后在 READY 按 q 停 actor；再停止 learner。Ctrl-C learner 时以最近已完成 checkpoint 为恢复点，不能声称未保存的最后几百次更新已经持久化。
- 用同样命令和相同 run 目录重启，恢复 checkpoint 和已保存 buffers。`--steps` 是累计目标，必须大于已保存步数。配置/初始数据改变会被契约检查拒绝，另建 v2 目录。
- 50,000 capacity、三路128图像、两个 replay 的图像底存约13.7 GiB，另有 JAX、batch 和临时数据。本机约125 GiB主存，采用这个起步容量以保留更多初始示范；小内存机器可调低，但启动器会拒绝装不下的初始 demo。在线 demo buffer 是环形缓存，独立人工片段还需额外帧槽，长时间训练可能淘汰最早片段；原始档案不被覆盖。
- 按新的 2 分钟上限，30 条训练示范若全部录满，共 72,000 个 transition，超过默认容量。此时在启动训练前将本地配置的 `training.replay_buffer_capacity` 调为 `100000`，两个 replay 的图像底存约27.5 GiB；按实际数据量和主存选择，不能为了装入 buffer 截断示范。

## 8. 可选 BC 基线与独立评估

BC 可用于检查示范是否可学、获得一个监督学习基线；它不是主线启动 HIL 的前置条件。本入口的 BC snapshot 和 SAC checkpoint 是两套模型/优化器结构，**不会自动把 BC 权重装进 SAC**。现有仿真用的 small-CNN BC→SAC 工具也不能直接套到本入口的 ResNet 模型上。

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py bc \
  --config configs/local/hil_insert.json \
  --dataset runs/hil_preheld/insert/dataset-v1 \
  --run-dir runs/hil_preheld/insert/bc-v1 --steps 10000
```

按 BC 报告中的 best checkpoint 选择 `checkpoints/step_XXXXXXXX`，用 `evaluate --checkpoint 该目录`。验证 MSE 低不能代替物理成功率。

SAC 评估固定一个实际存在的 checkpoint，例如500：

```bash
bash scripts/fr3_usb_python.sh scripts/hil_preheld.py evaluate \
  --config configs/local/hil_insert.json \
  --dataset runs/hil_preheld/insert/dataset-v1 \
  --checkpoint runs/hil_preheld/insert/rl-v1 --checkpoint-step 500 \
  --output runs/hil_preheld/insert/eval-500 --episodes 20 --execute
```

evaluate 先创建/恢复模型并完成 JIT，再允许 s 开始运动；s 后直接 policy 模式。仍可以接管，但这些成功记为 assisted，不能计入自主成功率。中止尝试计入尝试次数。评估结果与回合档案保存到单独目录，不上传 learner，不污染训练集。建议记录每个物理起始位置的偏差范围；最终验收使用固定版本、独立新试次，至少报告成功数/总试次和接管数。

## 9. 拔出与洛石迁移

拔出使用 `hil_unplug.json`、`task=unplug`、独立 task_version、`runs/hil_preheld/unplug/` 下的 dataset/rl/eval。起点是已插入并预夹持的插头；保持夹爪，人工示范沿允许方向拔出。可以复用已核实的工具和相机配置，但成功定义和训练数据分开。初版不自动调用插入策略复位拔出，也不自动调用拔出策略复位插入。

洛石接入目前需要补对应驱动，不能把 FR3 的 libfranka 入口改一个 IP 就使用。上层可复用本文全部流程；驱动需实现 `hil_backend.py` 的边界：

1. `prepare()`：相机、鼠标、机械臂/夹爪反馈准备；不启动动作。
2. `start(directory)` / `stop()`：显式启动/停止控制会话；具备驱动侧超时停止。
3. `observe()`：相同三路 RGB 和19维状态，并提供同主机 monotonic 时间、原设备时间和真实年龄；姿态/速度/wrench 必须转换到同一 TCP/基坐标约定。
4. `command(action, enabled)`：六维输入、明确物理尺度，返回已确认的命令序号和时间；未确认不能声称已执行。保留原始动作和限位/实际回执。
5. `mouse()`、`gripper(open/close)`、`close()`：夹爪仅在回合外，实测宽度进入 observation。

洛石的 SDK/服务、控制周期、夹爪协议和停止语义尚未在此工程确认，所以当前配置明确拒绝未知 backend。接入后先用同一离线测试，再做现场单步/保持/停止和一条采集验收。新的机器人控制尺度需要新契约、新示范，不直接声称 FR3 权重可无损迁移。

## 10. 可重复的软件验收与已知边界

```bash
# 无设备单元测试。
PYTHONPATH=serl_robot_infra:serl_launcher:examples \
  python -m unittest discover -s tests -p 'test_hil_preheld.py'

# 合成三视角数据→导出→真实BC更新→真实SAC actor/learner→buffer核对。
# output 要使用新目录；--training 需要已配置的 JAX/CUDA 环境。
python scripts/verify_hil_preheld.py \
  --output runs/hil_preheld/offline-check-001 --training
```

合成演练的“成功”来自脚本注入标签，用于验证奖励和存储，不代表学会物理插拔。现场待验证项包括：修复后的负载与接触控制表现、第三路相机/夹爪并发采集时延、鼠标六轴方向与实体按钮、真实策略推理加记录能否持续满足20 Hz、接管/停止/手动复位全过程。离线测试和配置检查通过，不会自动把这些项标为真机已通过。

# 本机 HIL-SERL 仿真与 FR3 预夹持迁移执行计划

日期：2026-09-20。目标已确认：**Franka Research 3（FR3）、单臂、预夹持插入**。当前先在无真机的工作站上完成 MuJoCo 物理环境、视觉策略、示范、在线 SAC、人工接管与独立评估，并提前准备 FR3 适配；硬件就绪后进入单独的真机验收阶段。首版不学习抓取和夹爪开合。

本文是实施计划，不是完成报告。本次依据已确认的 FR3 和预夹持范围修订原计划，核对仓库代码与官方模型/控制栈资料；没有安装环境、运行训练或连接机器人。下文明确区分现有入口与待开发入口。第 1 节工作站信息沿用本计划首次检查记录，不表示此次重新验收了运行环境。

执行进度（截至 2026-09-24）：P0～P3 已验收；见 [P2 共用契约与任务报告](reports/sim/p2-20260920/README.md)和 [P3 数据采集报告](reports/sim/p3-20260920/README.md)。P4：本轮 P4 工程门槛通过；BC 独立 50/50 成功。奖励独立脚本测试 precision/recall 100.00%/100.00%；200 回合闭环奖励 99.49%/98.50%，物理成功率 100.00%。 见 [修复报告](reports/sim/p4-fix-20260920/README.md)。此前 v3 奖励模型因复测低于门槛已撤回资格，[首轮失败报告](reports/sim/p4-20260920/README.md)保留；默认仍为显式 oracle 奖励。P5 已于 2026-09-23 通过工程验收：10,000 条 MuJoCo 环境 transition、1,000 次外层 / 2,000 次优化器更新，真实更新覆盖 327.4 秒；参数同步、纠正双 buffer 分流、正常续跑与中断恢复通过。见 [P5 报告](reports/sim/p5-20260923/README.md)。P6 工程实现与自动验收已通过：窗口按下/松开/失焦、暂停复位、Esc 保存退出、24 个 synthetic 接管段及双 buffer 动作/图像核对；**20 段真人接管尚待操作者完成，P6 不标为完整通过**。另交付独立的简化 USB-A 机械插拔 MuJoCo 窗口与视频；见 [P6 报告](reports/sim/p6-20260924/README.md)。P7 尚未开始。下文保留原计划与首次检查记录。

2026-09-27 USB 扩展：双母口任务另行通过 P5 在线工程验收（10,000 条采样、1,000 次外层更新、同步与中断恢复）。P6 真人输入/训练链路核验通过：54 个真实接管段、157 条纠正均进入两个缓冲区；本次未成功插入，用户反馈键盘较难，另增加鼠标目标模式。当前共享 SAC 尚无自主插入成功，不能以原 BC 连续插拔演示替代在线策略评估。见 [USB 在线与接管报告](reports/sim/usb-online-20260927/README.md)。

## 1. 结论与本机起点

采用 **MuJoCo FR3 模型 + 独立 `nubelax_sim` Gymnasium 环境 + 原有 HIL-SERL Actor/Learner**。先做“物体已经夹好、孔座固定、FR3 完成对准和插入”，随后扩大扰动。仿真与未来 `fr3_preheld` 真机实验共用版本化策略契约，在 P1/P2 就对齐模型、工具、动作与观测语义，不再等仿真结束才适配。

第一里程碑是能看见、能操纵、有真实接触的 FR3 仿真环境；无真机阶段交付可重复运行的 HIL-SERL 训练闭环和离线验证过的策略接口，真机阶段交付有现场证据的 FR3 预夹持训练与评估。BC 是对照基线，不是整个复现的终点。上游提供的是以真机为中心的 RL 软件和示例，本地需要补充物理任务环境。[上游说明](https://github.com/rail-berkeley/hil-serl)

迁移优先复用 actor/learner、replay、示范/接管、记录和评估工具；仿真策略权重只是待验证的初始化候选。真机基线允许用真实示范重新训练，不默认混入仿真 replay 或直接沿用仿真奖励分类器。预夹持已经排除抓取学习，但工件是否为圆柱、带键连接器或带线缆仍未确认；圆柱 peg 只作为首个调试任务，不能据此宣称已覆盖锁止、柔性牵拉或电气连通。

| 检查项 | 本次实际观察 | 对计划的影响 |
| --- | --- | --- |
| 源码 | HEAD `2554c1a`；存在用户对 `docs/stage3-preflight-20260910.md` 的未提交修改 | 保留已有修改；新增独立计划 |
| 系统 / CPU | Ubuntu 24.04.5，x86_64；Core Ultra 9 285K，24 个逻辑 CPU | MuJoCo CPU 物理步进，本机 GPU 负责渲染及 JAX |
| GPU | RTX PRO 5000 Blackwell，compute capability 12.0，约 48 GB 显存；驱动 595.91.07 | 需要新的本机依赖验收，不能直接沿用 H20 结论 |
| 内存 / 磁盘 | 约 125 GiB RAM；仓库分区约 1.1 TiB 可用 | 足够开始单环境训练；仍限制 replay 与视频规模 |
| Python | 当前 shell 只有系统 Python 3.12.3；未发现可用 Conda 命令及常见安装目录 | 新建 Python 3.10 `hilserl` 环境；不改系统 Python |
| 旧环境 | `/opt/conda/envs/hilserl/bin/python` 不存在 | 脚本通过 `HILSERL_PYTHON` 指向本机解释器 |
| 已有能力 | Mock HTTP、19 项协议测试、BC/SAC/分类器检查、Actor/Learner 联调脚本 | 复用代码，在本机重新验收 |
| 旧报告 | 保留 19/19、9/9 的历史日志；干净复现清单列出的 87 个产物在本机缺失 | 历史成功不代表本机环境或 checkpoint 已恢复 |
| 物理仿真 | 未找到物理任务实现；现有 Mock 是离散运动学和合成诊断图 | 需要开发模型、控制器、渲染、任务与数据采集 |
| 目标硬件 / 操作范围 | 用户确认 FR3、预夹持 | 使用 FR3 模型；策略保持六维，夹爪不由策略开合 |
| 现场配置 | FR3 硬件修订、System Image、FCI 状态、夹爪、工具、工装、相机与控制机尚未登记 | P0 建立配置清单；未知项明确使用仿真候选值，不声称已与实物一致 |

参考本地背景：[旧计划](plan-0909-2.md)、[Mock 契约](stage2-mock-guide.md)、[旧阶段三安排](stage3-preflight-20260910.md)、[Franka 流程](franka_walkthrough.md)。旧文档的 H20、服务器路径和推送失败属于历史上下文。本次本机开发按下列技术依赖推进，远端推送单独处理。

## 2. 交付层次、排期与通过条件

按一个主要实施者估计，首个物理环境约 **3～5 个工作日**，P0～P6 与首轮单种子评估约 **10～14 个工作日**，均为依赖和接触调试顺利时的乐观估计。完整 P7 多种子实验按 P0/P5 实测采样与更新速度另排预算；FR3 驱动适配、现场标定、工装调试和真机训练另计。Blackwell 依赖迁移失败或接触调参困难时顺延，以验收结果推进；以下时间不代表已完成工作或收敛承诺。

| 阶段 | 预计工作日 | 具体工作 | 必须留下的验收证据 |
| --- | --- | --- | --- |
| P0 本机与 FR3 基线 | D1～D2 | Python 3.10；Blackwell JAX 兼容迁移；复跑 Stage 1/2；登记 FR3 控制栈与待确认工装参数 | `pip check`；GPU 上 BC/SAC/分类器更新与恢复；19 项协议测试；1000 步 Mock 联调；本机锁定文件；FR3 配置清单 |
| P1 物理场景 | D3 起 | FR3、桌面、预夹持圆柱 peg、凸几何孔座；EGL/窗口；笛卡尔阻抗控制与参考限幅 | 模型来源与修订记录；双视角 PNG/视频；碰壁阻挡和力；小幅动作响应；1000 步无 NaN；资源回收 |
| P2 共用策略契约 | D4～D5 起 | `nubelax_sim` 注册；共用 schema；FR3 适配器的离线转换；reset、奖励与终止 | 带标记状态、颜色、方向/尺度和力变换测试；无头/窗口；20 个 seed；成功/近失/穿墙反例；spec-only 无硬件副作用 |
| P3 数据 | D6 | 自动专家、成功/失败录制、episode 切分、回放 | 至少 100 个独立 episode；至少 60 成功、40 失败；清单、分割、视频、动作与图像时序检查 |
| P4 BC 与奖励 | D7～D8 | BC 最少 1000 次更新；分类器补采、训练及独立验证；checkpoint 恢复 | BC 曲线和独立 rollout；分类器至少 300 成功/100 失败 episode 的数据；precision/recall/混淆矩阵/误报；模型与优化器恢复 |
| P5 在线闭环 | D9～D10 | 原 RLPD learner/actor 接 MuJoCo；脚本纠正；停止与恢复 | 至少 10000 个物理环境 transition、1000 个 learner 外层更新；两个进程各持续至少 5 分钟；参数同步与纠正分流证据 |
| P6 人工接管 | D11 | 窗口键盘接管；暂停、松键、窗口失焦和继续策略 | 真人操作视频及日志；至少 20 次接管段；接管动作同时进入 online/demo；无输入时不误记接管 |
| P7a 首轮评估 | D12～D14 起 | 单种子工程评估、视觉依赖与迁移诊断、恢复和归档 | 指定模型 100 个独立 episode；孔位/相机变化及图像遮蔽诊断；失败类型；可搬迁归档；不宣称统计对照已完成 |
| P7b 完整对照 | 吞吐实测后排期 | 完成原定多种子对照与泛化评估 | 3 个训练 seed 的自动对照；每个模型 100 个独立评估 episode；人工运行单列；完整报告 |
| P8 FR3 真机衔接 | 准备工作与 P0～P7 并行；现场时间另计 | 适配控制栈、标定、预夹持遥操作、真机数据/奖励、在线 HIL 与独立评估 | 第 11 节逐项现场证据；无硬件时只交付离线适配与待验收清单 |

P2 通过可交付“仿真环境搭建完成”；P5 通过可交付“仿真 RL 软件闭环完成”；P6 通过才计入“人工 HIL 流程完成”。若只完成 P2，报告中不得写成完整论文复现。

FR3 的版本调查、控制机准备和适配代码从 P0 并行推进；P2 后可验证现场接口。真机在线 HIL 需先通过 P5/P6 软件闭环及 P8 现场前置项，不要求等待 P7b 多种子长实验，也不要求先证明仿真权重可直接部署。

## 3. P0：本机环境与 Blackwell 兼容性

### 3.1 环境路线

旧 `environment/constraints-server.txt` 锁定 JAX 0.4.35、jaxlib 0.4.34、CUDA 12.6、cuDNN 9.3。它是 H20 的历史基线，不直接作为 Blackwell 的 GPU 安装方案。

本机首选候选为 **Python 3.10 + JAX/jaxlib 0.6.2 + CUDA 12.8 及以上兼容的 CUDA 12 用户态库**。JAX 0.6.2 提供 Python 3.10 wheel；0.7.0 开始要求 Python 3.11，因此不能简单升级到最新版。版本可安装不等于整个仓库可用，以下检查全部通过后才生成正式本机锁定文件。[JAX 变更记录](https://docs.jax.dev/en/latest/changelog.html)、[JAX 安装说明](https://docs.jax.dev/en/latest/installation.html)

需要同时检查 Flax、Optax、Chex、Orbax、Distrax、TensorFlow Probability、TensorFlow/tf-keras、SciPy 和 ml-dtypes 的依赖组合。**不得把新 JAX 与旧 server lock 混装，也不得用 `--no-deps` 或忽略 `pip check` 掩盖版本冲突。** `nvidia-smi` 的 CUDA 13.2 是驱动能力信息，不能证明 Python 环境已经有正确的 CUDA runtime。

### 3.2 现在已有的准备入口

下面命令是实施时执行的环境准备示例；本轮没有执行安装。首次从 [Miniforge 官方发行页](https://github.com/conda-forge/miniforge) 下载 `Miniforge3-Linux-x86_64.sh` 及对应 SHA-256 文件，校验后安装到 `$HOME/miniforge3`，保存安装器版本和 SHA。不要覆盖同名已有环境。

```bash
cd /home/operator/Workspace/vla/hil-serl
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -n hilserl python=3.10 pip -y
conda activate hilserl

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl

test -f "$HOME/.serl/resnet10_params.pkl" || \
  install -D -m 644 examples/experiments/resnet10_params.pkl "$HOME/.serl/resnet10_params.pkl"
sha256sum examples/experiments/resnet10_params.pkl "$HOME/.serl/resnet10_params.pkl"
```

权重期望 SHA：`175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b`。TensorFlow 在进程启动后、创建 GPU 运算前设置 `tf.config.set_visible_devices([], "GPU")`，GPU 计算交给 JAX；不能用全局 `CUDA_VISIBLE_DEVICES=-1` 同时关掉 JAX。

P0 新增 `environment/requirements-local.in` 与 `constraints-local-candidate.txt`。前者从原 `serl_launcher/requirements.txt` 复制依赖，但必须将其中硬编码的 `scipy==1.11.4` 替换成 `scipy==1.13.1`，再加入 `jax[cuda12]==0.6.2`、`-e ./serl_launcher`、`-e ./serl_robot_infra`、`easyhid`、`mujoco==3.3.7`。两个本地包会带入固定提交的 agentlace 等依赖。不能继续通过 `-r` 引入未修改的旧 requirements，否则 SciPy 的精确版本会冲突。

`constraints-local-candidate.txt` 的首轮内容如下。它们是核对官方包元数据后的候选，尚无本机运行保证；constraints 本身不触发安装，所需包须由上面的 requirements 或其依赖引入。

```text
jax==0.6.2
jaxlib==0.6.2
jax-cuda12-plugin==0.6.2
jax-cuda12-pjrt==0.6.2
numpy==1.26.4
scipy==1.13.1
ml-dtypes==0.5.1
flax==0.10.6
optax==0.2.5
chex==0.1.89
orbax-checkpoint==0.11.13
distrax==0.1.5
tensorflow==2.19.0
tensorflow-probability==0.25.0
tf-keras==2.19.0
gym==0.26.2
gymnasium==0.29.1
opencv-python==4.10.0.84
moviepy==1.0.3
mujoco==3.3.7
nvidia-cuda-nvcc-cu12>=12.8,<12.9
nvidia-cuda-runtime-cu12>=12.8,<12.9
nvidia-cuda-cupti-cu12>=12.8,<12.9
nvidia-cuda-nvrtc-cu12>=12.8,<12.9
nvidia-nvjitlink-cu12>=12.8,<12.9
nvidia-cudnn-cu12>=9.8,<9.9
```

依据：[JAX 0.6.2 依赖](https://raw.githubusercontent.com/jax-ml/jax/jax-v0.6.2/setup.py)、[Flax 0.10.6 依赖](https://raw.githubusercontent.com/google/flax/v0.10.6/pyproject.toml)、[TensorFlow 2.19 依赖](https://raw.githubusercontent.com/tensorflow/tensorflow/v2.19.0/tensorflow/tools/pip_package/setup.py)。不要安装 `tensorflow[and-cuda]` 额外引入其旧 CUDA 组合。Distrax 0.1.6 要求 JAX ≥0.7，不能在此候选中直接升级；TFP 0.25 的官方测试 JAX 仍是 0.4.35，所以依赖解析后还必须检查实际分布运算和梯度。[Distrax 依赖](https://raw.githubusercontent.com/google-deepmind/distrax/v0.1.6/requirements/requirements.txt)、[TFP 发布说明](https://github.com/tensorflow/probability/releases/tag/v0.25.0)

先解析再安装：

```bash
# 两个 local 文件是 P0 的交付物；当前尚不存在。
python -m pip install --dry-run --report /tmp/hilserl-local-resolve.json \
  -c environment/constraints-local-candidate.txt -r environment/requirements-local.in
python -m pip install \
  -c environment/constraints-local-candidate.txt -r environment/requirements-local.in
python -m pip check
```

MuJoCo 3.3.7 是为本任务选定的起始版本，提供 Python 3.10 Linux wheel；不是声称本机已通过验证。选定的 FR3 模型必须与该版本实际加载验证，不搭配未固定的模型主分支持续漂移。[MuJoCo 3.3.7 发布信息](https://pypi.org/project/mujoco/3.3.7/)

系统库按缺失项补装 EGL/OpenGL、GLFW、FFmpeg，以及现有 SpaceMouse 模块导入需要的 HID 库。仿真进程无需 ROS、libfranka、真机控制器或机器人地址；FR3 控制端按第 3.4 节单独准备。仿真使用 CPU 物理引擎和 EGL 渲染，第一版不引入 MJX/Isaac Sim 的另一套训练栈。

### 3.3 必须实施的代码兼容与验收

1. 将仓库内 `jax.tree_map/tree_leaves` 改为 `jax.tree_util.tree_map/tree_leaves`；范围含 `common.py`、数据集、增强、wrapper、训练入口与分类器。不能只改 `train_rlpd.py`。
2. JAX 0.6.2 仍提供已弃用的 `PositionalSharding`，这一版不必重写所有分片。检查 Flax checkpoint、TFP/Distrax 的 sample/log_prob/grad；`actor_critic_nets.py` 的 affine `distrax.Lambda` 在设置 low/high 时可能触发旧自动求逆代码，需提供显式逆函数/常量 Jacobian 或使用等价 `ScalarAffine`，并检查边界和 log-prob。保持模型含义与数据契约不变。[精确版本的分片 API](https://raw.githubusercontent.com/jax-ml/jax/jax-v0.6.2/jax/sharding.py)
3. 给所有训练入口统一 TensorFlow CPU 初始化；根据实际后端更新 `verify_stage1.py` 的依赖版本采集，不能为了通过而删掉模型更新检查。
4. 从仓库根执行现有验证：

```bash
python -m compileall -q serl_launcher serl_robot_infra examples scripts
export HILSERL_PYTHON="$(command -v python)"
JAX_PLATFORMS=cuda bash scripts/reproduce_stage2.sh
```

脚本已经包含依赖/GPU/BC/SAC/分类器/恢复检查、19 项协议测试及 1000 步 Mock 联调。输出必须显示 NVIDIA GPU，并有真实参数变化；仅 `import jax`、矩阵乘法或看到设备名称不足以验收视觉训练。为新的依赖组合补做 100 次连续视觉 SAC 更新、分布 sample/log_prob/grad 和 checkpoint 往返，防止单步检查漏掉运行问题。

通过后导出 `requirements-local.lock.txt`、Conda 显式清单、实际 CUDA/cuDNN 包版本与 wheel/源码来源。editable 安装在锁定文件中改成仓库相对路径。保留旧 server lock，不覆盖历史基线。

若 Blackwell 路线连续排查一天仍未打通，继续在 Python 3.10 的独立 CPU 基线环境开发 P1～P3，并记录 GPU 训练阻塞；不能宣称 P0 GPU 通过。需要更新 Python 主版本或改用另一台 GPU 的方案单独说明，当前计划不默认改变 Python 3.10 要求。

### 3.4 FR3 配置清单与控制栈

P0 建立 `configs/fr3_preheld/hardware_manifest.example.json`，实际部署值保存在忽略目录。机器人地址、相机序列号和凭据通过本地配置或环境变量传入。清单逐项区分“已确认 / 待现场测量 / 仿真候选”：

| 项目 | 必须登记的内容 | 冻结时点 |
| --- | --- | --- |
| FR3 本体与软件 | Arm/Control 修订、System Image、FCI 是否可用、匹配的 `libfranka` 与驱动版本 | P0 调查；P8 接入前确认 |
| 夹持与工具 | 夹爪/夹具型号、夹持宽度、TCP 到工件尖端变换、工具质量/质心、夹持偏差 | P1 用候选；真实尺寸到手即更新；P8 标定 |
| 工件与孔座 | 几何/CAD、间隙、插入深度、安装位姿、是否有方向键或锁止、可观测成功信号 | 最终任务数据采集前冻结；未知时数据只标记调试任务 |
| 相机 | 实际数量/位置、内外参、视场、裁剪、分辨率、帧率和采集时间戳 | P2 冻结候选布局；P8 实测复核 |
| 控制与状态 | 阻抗实现、参考更新/限幅、增益、周期、力来源及参考点、停止/恢复机制 | P1/P2 定义语义；P8 测响应与时序 |

控制机软件按实际 FR3 系统版本查 [FCI 软件兼容说明](https://frankarobotics.github.io/docs/compatibility.html) 和 [FR3 官方兼容矩阵](https://franka.de/fr3-compatibility-matrix) 后锁定，不在未知 System Image 时预选 `libfranka` 版本。训练工作站的 Python/JAX 锁定文件不承担实时控制机的依赖管理；高频控制与停止机制运行在满足驱动实时要求的控制端，actor/FR3 adapter 通过上层服务交换命令和观测，GPU learner 负责训练与参数广播。

当前仓库 `franka_server.py` 使用 `rospy`、`roslaunch` 和 `dynamic_reconfigure`；上游 [SERL 控制器](https://github.com/rail-berkeley/serl_franka_controllers) 采用 ROS 1，且其 [默认配置](https://github.com/rail-berkeley/serl_franka_controllers/blob/main/config/serl_franka_controllers.yaml) 含 `arm_id: panda` 和 Panda 关节名。它们不是已验证的 FR3 即插即用后端。实施时只选择一条经兼容性审查的路线：已有可用 ROS 1 控制机则参数化 FR3 description、arm_id、关节名和 launch；否则按官方兼容组合采用 [FR3 ROS 2 驱动](https://github.com/frankarobotics/franka_ros2)，实现对应的控制器/服务适配。两条路线都须冻结源码版本并验收，不能将本机 Ubuntu 24.04、旧 ROS 1 服务与 ROS 2 混作同一套已可运行环境。

## 4. P1～P2：物理任务与环境契约

### 4.1 模型、控制与相机

- 从 MuJoCo Menagerie 的 [FR3 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3) 起步；核对实物修订与官方描述后确定是否使用 [FR3 v2 模型](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_fr3_v2)，不能仅凭“FR3”名称默认两者可互换。固定实际加载通过的提交、模型 SHA 和许可证。当前模型声明最低 MuJoCo 3.1.3，3.3.7 满足声明门槛，仍须完成本机加载与步进验证。P1 验收必须使用 FR3，Panda 不能替代其通过证据。
- 场景包含桌面、固定孔座、FR3 和预夹持工件；建模实际末端夹爪/夹具的质量、碰撞几何和 TCP 偏置。首个调试版本把刚性 peg 固定到工具，跳过抓取；后续按实测夹持偏差扰动工具到 peg 的变换。刚性固定近似不覆盖夹持滑移或柔性线缆，真机日志需单独记录这类失败。
- 圆柱 peg 初始半径 5 mm、有效插入长度约 20 mm；孔内切半径初始 5.5 mm，目标深度初始 15 mm。孔壁用多个凸体拼成开放孔腔，正确保留桌面/底座避空，不用单个凹 mesh 碰撞体“挖孔”。这些尺寸只是调试候选；实际工件/孔座尺寸确定后建立任务版本，再采正式迁移数据。MuJoCo 常规 mesh 碰撞使用凸化表示，孔几何必须检查。[建模说明](https://mujoco.readthedocs.io/en/3.3.7/modeling.html)
- 策略频率候选 20 Hz；物理/仿真控制步长 0.001 s，每步 50 个子步。P1 使用带参考限幅的笛卡尔阻抗控制，经 Jacobian 映射到关节力矩执行器，并明确重力/动力学补偿和零空间项。Menagerie 自带的是关节位置执行器，必须显式替换/配置，不能把模型默认位置伺服算作阻抗控制已完成；IK 可用于 reset/可达性检查。固定增益、力矩/力矩变化率和参考误差限制，步进中不直接修改 `qpos`/TCP 送工件入孔。仿真步长不代表已验证真实控制频率或实时性能。
- 高层增量相对于接纳命令时的实测 TCP：平移目标为当前位置加缩放增量，旋转目标为缩放 rotvec 左乘当前姿态。高频控制器再执行参考误差限制；不能让撞墙后的目标无限累积。记录高层接纳命令与子步实际参考轨迹，真机控制端实现相同语义。
- 工作空间以工装坐标配置，使用标定变换映射到 FR3 基坐标；边界由 FR3 可达性、关节限制、桌面和工具几何确定。动作限幅、参考误差上限和仿真力阈值写入配置；子步检查过力及数值异常。保存自由空间小幅阶跃和受控接触的位移/力曲线，作为 P8 真机响应比对基线；没有实测曲线时不声称动力学已经匹配。
- 相机候选为腕部近景、侧上方全局两个视角；使用既有输入键 `wrist_1`、`wrist_2`，元数据明确每路实际安装位置。P2 前冻结候选内外参、视场及裁剪，真机按可实施布局复核，布局变更需新配置版本。策略分辨率 128×128，展示视频可用 640×480；键名和 shape 相同不等于视角匹配。
- 训练用 EGL 无头模式；交互预览用独立窗口路径，在创建 MuJoCo/OpenGL 上下文之前选择后端，窗口依赖延迟导入。[MuJoCo Python 渲染和 viewer](https://mujoco.readthedocs.io/en/3.3.7/python.html)

### 4.2 契约必须精确到含义

| 字段 | 约定 |
| --- | --- |
| experiment / schema | 仿真 `nubelax_sim`、真机 `fr3_preheld`；共用 `fr3-preheld-v1`，与旧 `nubelax-mock-v1` 独立 |
| `action` | `(6,)` float32，范围 `[-1,1]`，固定基坐标的 `delta_xyz + delta_rotvec` |
| 动作比例 / 周期 | 候选平移 0.002 m/步、旋转 0.02 rad/步、20 Hz；旋转左乘；每次运行固定配置。真机启动若需降尺度/频率，保存新配置并同步仿真对照，不能无记录地直接使用旧 checkpoint |
| `state` | `(1,19)` float32，严格按 `pose6, velocity6, force3, torque3, gripper1` 排列 |
| 状态位姿 | FR3 基坐标中的 TCP xyz，单位 m；姿态 Euler xyz，单位 rad；不使用 reset-relative 位姿；内部四元数顺序转换有单独测试 |
| 速度与力 | TCP 点的线/角速度，m/s、rad/s；关于 TCP 点的外力/力矩，N、Nm，全部在基坐标表达；记录传感器/估计来源、载荷补偿、零点、滤波与时间戳 |
| `gripper1` | 夹持开口宽度，单位 m；仿真使用配置宽度；固定夹具可用标记为配置值的常量。真机有反馈则记录实测值，无反馈不能伪称传感器读数；夹爪不由六维策略动作控制 |
| 图像 | 两路 `(1,128,128,3)` uint8 RGB；渲染 RGB 直接进入策略；真实 BGR 采集路径在适配器转换一次，显示/编码接口各自显式声明颜色约定 |
| `executed_action` | 接管和限幅后送入控制器的归一化六维命令，仍在策略坐标系；接触造成的实际 TCP 位移另记 |
| `intervene_action` | 仅接管发生时提供；与最终执行动作坐标一致；来源另记 `human/scripted/none` |
| `info` | `succeed`、判定来源、终止原因、峰值力、episode UUID、seed、观测/动作时间戳、schema/任务/标定版本；仿真另记真值深度和随机参数，真机只报告实际可测量项 |
| `fake_env=True` | 只构造 spaces；不联网、不读模型、不创建渲染和输入设备；reset/step 明确拒绝 |
| transition | `dones = terminated or truncated`；`masks = 1 - terminated` |

接触时“推了但没动”的执行命令仍然非零，不能按位移/动作比例反推出 action。仿真器数组记录时复制，避免 MuJoCo 原地更新让旧帧被覆盖。

共用契约由独立纯数据模块定义，仿真与 FR3 adapter 均直接输出该契约；P2 就用录制/构造的 FR3 原始状态 fixture 验证转换，不要求联网或加载 ROS。现有 `RelativeFrame` 会改变动作、位姿和速度语义，且与 `GripperCloseEnv` 一样没有完整处理 `executed_action`；新实验不直接叠加旧 wrapper 链。状态按明确切片组装，不依赖 `gym.spaces.Dict` 的隐式 flatten 顺序。现有 RAM 示例的动作尺度和默认周期也不能直接继承。

本次统一为 RGB：旧 NubelaX Mock 的输出是 BGR，而现有 Franka 相机采集 BGR 后在 `FrankaEnv.get_im()` 翻转为 RGB。保持旧 Mock 协议和历史测试不变，新 schema 用已知红/蓝色块验证通道；旧数据/权重必须核对 schema，不能仅凭 shape 静默混用。

FR3 力数据适配不能只更换字段名：旧服务读取 `K_F_ext_hat_K`，其坐标与参考点未必是本契约的基坐标/TCP。适配器需根据实际驱动定义旋转力与力矩，并在参考点不同处处理力矩平移；记录工具载荷补偿和空载偏置。仿真输出对应 TCP 外部 wrench，保留原始接触/传感器量用于审计，不能用未转换的单个 contact force 冒充同一传感器通道。

P2 必须通过以下离线共用测试：19 维标记值与单位；非单位姿态下各平移/旋转轴方向、左右乘和逆变换；动作限幅后 `executed_action`/`intervene_action` 一致；已知力和力臂的 wrench 变换；RGB 色块和相机键；`terminated/truncated/masks`；两种 backend 的 spec-only 均无硬件副作用。一个策略构建入口应能接受两者的 spaces。P8 再用实测状态、图像和小幅动作复核，离线通过不替代现场通过。

### 4.3 奖励、终止、随机化

首版使用物理真值稀疏奖励：成功当步 `reward=1, terminated=True`，其他正常步为 0。配置明确孔口中心/轴向、peg tip、TCP 到 tip 的刚性变换：从孔口平面沿孔轴向内为正深度，reset 时 tip 在孔口上方初始 20 mm。成功要求深度 ≥15 mm、tip 横向偏差 ≤0.2 mm、轴线倾角 ≤1°、按仿真时间连续保持 0.2 s、没有过力或越界。孔口上方、插在孔壁外侧、穿墙都不得算成功；力阈值初始候选 10 N，经空载与接触调试确认，仅用于本仿真。

卡滞候选定义：有持续向内命令且接触力 >2 N，在 1 s 窗口内插入进度 <0.2 mm；回撤或停住不能被当成卡滞。过力、越界、卡滞触发任务失败 `terminated=True`；200 步时间上限 `truncated=True`。reset 后先零目标保持 0.2 s，检查姿态可达、无初始穿透、TCP 速度 <1 mm/s、力回到标定空载范围，最多等待 1 s，否则 reset 报错并记录。所有阈值在 P2 调试后冻结并版本化。NaN、渲染故障或控制器异常作为基础设施错误中止并单列，不能输出伪成功或悄悄从成功率分母剔除。

| 难度 | 初始 XY | roll/pitch | 摩擦、间隙 | 进入条件 |
| --- | --- | --- | --- | --- |
| L0 控制/接触调试 | 确定性中心及几个碰壁姿态 | 0 | 固定 | 正确移动、接触阻挡、成功反例测试 |
| L1 最小插孔 | ±1 mm | ±1° | 摩擦固定；径向间隙 0.5 mm；无延迟 | 自动专家 20 个 seed 成功率至少 90% |
| L2 鲁棒插孔 | ±3 mm | ±3° | 摩擦 0.3～0.8；径向间隙 0.25～0.75 mm；仍无延迟 | L1 完成训练与固定种子评估 |
| 扩展：有方向连接器 | 重新冻结分布 | 含 yaw | 键槽/矩形碰撞几何 | 单独任务版本与数据集 |

圆柱 peg 的 yaw 几何对称，yaw 随机化用于检验不变性，不能人为加 yaw 成功门槛假装验证连接器方向对齐。相机、光照、颜色随机化在 L1 学会后逐项加入。孔位、深度和真值接触状态可供专家/奖励/评估使用，不作为新增的策略特权输入。

固定孔座 + 绝对 TCP 位姿允许策略记住目标坐标，这是首个工程任务允许的解法，但不能据此宣称已学会视觉定位。P7 另设孔座 XY/朝向变化、相机外参/光照变化和夹持偏置的诊断分布，与训练 reset 扰动独立。范围根据工装安装与标定误差设定；暂无实测范围时明确标为仿真假设。需要覆盖这些变化的策略再在独立训练范围随机化，不用最终诊断集调参。

旧计划中的 0～2 控制步延迟移到独立扩展实验：先增加动作/观测历史并发布新的 schema，区分当前接纳命令与队列延迟后 `applied_action`。Replay 保留当前决策的接纳命令，实际延迟施加的旧命令单独记录，不能用旧 action 覆盖当前 transition；首版冻结的单帧 19 维输入不承诺覆盖这一延迟模型。

P8 必须测量相机采集到决策、决策到控制器接纳的延迟、抖动和状态新鲜度。明显的多周期排队或历史依赖若无法通过传输/调度整改消除，先进入上述 schema 扩展并重新验证，不能以 L1/L2 无延迟成功代替真机时序验收。

## 5. P3～P4：数据、BC、奖励分类器

1. 实现自动专家：接近→姿态/XY 对准→低速插入→必要时小范围搜索→回撤。只通过 env.step 行动，不能瞬移或强写成功标志。记录来源 `scripted`；第一轮 20 个 seed 达到 90% 后再批量采集。
2. 收集至少 100 个独立 episode（至少 60 成功、40 失败）；实现单独负例轨迹生成器，通过受控偏移、提前停下和限速触发侧向卡住、姿态错误、浅插、孔外下降、超时/过力，每类至少 5 个 episode。所有轨迹仍经过正常控制与终止规则。成功数据不足时修控制器/几何，不重复终态凑 episode 数。后续训练效果不足时扩到 300～500 episodes。
3. 录制观测、next_observation、策略动作、接管动作、执行命令、实际 TCP 位移、reward、两类 done、时间戳、任务/模型/schema 版本、seed、随机参数和终止原因。每个 episode 独立文件，写临时文件后原子重命名。
4. 按 episode 分层划分 train/validation/test，建议 70/15/15，固定 split 清单；同一轨迹的近邻帧不跨集合。再预留与数据集完全分离的最终评估 reset seed，调参不看最终测试集。
5. 导出标准 transition pickle 给现有 replay；完整元数据和图像/视频用独立清单关联。仅成功示范进入初始 demo buffer；失败数据用于分类器与诊断，不能全部当作 BC 专家动作。
6. 扩展 `examples/train_bc.py`：显式 `--demo_path/--validation_path`、最终 checkpoint、恢复训练和验证指标；不继续隐式读工作目录下所有 `demo_data/*.pkl`。移除“所有零动作都丢弃”的筛选，保留到位保持、接触后停住等有效专家动作，仅按标注排除无效记录。先 1000 次真实 update 冒烟，再按验证曲线进行 10000～20000 次候选训练。
7. BC 评价报告归一化动作误差、独立 seed 成功率和失败类型；离线 loss 下降不能替代 rollout。保存参数、优化器、RNG、更新数和配置，验证读回后动作一致、再更新一次参数变化。
8. 分类器复用现有网络和训练逻辑，补显式路径、checkpoint 路径、验证集和测试集。另采分类器数据至少 300 个独立成功 episode、100 个失败 episode，再按 70/15/15 分组。成功即终止，一条成功轨迹只保证一个成功终帧；不能用最初的 60 条示范凑出 200 个独立成功帧。训练集至少 200 个正状态、1000 个真实负状态，负样本重点包含浅插和近成功，并报告各集合的 episode 数。按被送入分类器的那个观测的物理状态标注，成功的 next_observation 不能误贴到前一帧 observations；成功轨迹的接近帧仍是负例。
9. 阈值只在 validation 选择；test 一次性报告 precision、recall、混淆矩阵、假阳性样例及样本数。进入 learned-reward 试验的初始目标：precision ≥98%、recall ≥90%，不足则补近失样本；按 episode 聚类计算置信区间，不能把相关连续帧当作独立样本或凭少数帧声称可靠。

分类器先做可观测性检查：128×128 的单帧图像是否能分辨到位与浅插/孔外近失。现有图像分类器不能独立判定“保持 0.2 s”和“无过力”；这些条件留给有历史与状态输入的任务逻辑。若完整成功标签包含图像不可辨认的条件，记录分类器指标的限制，不以无限补帧承诺达标；可先继续 oracle 闭环，在后续独立版本中引入状态/历史或真实到位信号。现有 `num_epochs` 每次循环只做一次 batch 更新，报告实际 update 数，150 不能解释成遍历完整数据集 150 遍。

物理真值奖励模式先跑通在线学习；分类器奖励作为单独实验模式，权重在一次训练中固定。首个对照只替换奖励：分类器每回合首次越过阈值时给一次奖励，终止仍由同一套物理成功/失败/超时规则决定，避免误报导致提前结束评估。它属于保留真值终止的仿真奖励对照，不是直接可用的真机奖励配置。分类器预测成功、真实成功、两者分歧分开记录，不能用“预测奖励=1”计算最终成功率。

当前 `record_demos.py` 每步送零动作并依赖接管，而且默认打开 classifier，因此需要专门的仿真 collector 解开启动依赖。BC checkpoint 不直接恢复为 SAC：默认 SAC 重新初始化，加载同一组成功 demo buffer；明确不实现隐式权重迁移。

## 6. P5～P6：在线学习与真人接管

复用 `examples/train_rlpd.py --learner/--actor`、Agentlace、现有 replay 和参数广播。MuJoCo 在 actor 进程内运行，无需再增加一个伪装 Mock 的 HTTP server；learner 只需要规格。

| 配置 | 起步值与原因 |
| --- | --- |
| encoder / mode | `resnet-pretrained`；`single-arm-fixed-gripper` |
| batch size | 冒烟 16，正式先 64；依据显存实测再升至 128/256 |
| replay capacity | 冒烟两个 buffer 各 20000；正式候选各 50000 |
| training_starts | 1000 条 online transition，启动前已有成功 demo |
| demo / online | 保持现有每批各一半 |
| cta_ratio | 2；每个 learner 外层循环一次 critic-only、一次联合更新 |
| steps_per_update | 初始 50；在现有代码中用于参数广播间隔，不等于严格的 env-step/update 比 |
| checkpoint / buffer | learner 每 1000 外层循环；actor 每 1000 transition；正常退出保存尾部 |
| 冒烟预算 | actor 10000 transition，learner 1000 外层循环，各存活至少 5 分钟 |
| 正式起步预算 | 每训练 seed 100000 actor transition、50000 learner 外层循环；记录实际执行与数据复用比 |

两路 128×128×3 uint8 图像每 slot 共 98304 B，两个 20000 容量的 memory-efficient buffer 仅图像约 3.93 GB；两个 50000 容量约 9.83 GB。不要盲用默认两个 200000 buffer（仅图像约 39.3 GB）。普通分类器 ReplayBuffer 还会存 next observation，容量按实际数据设定，避免默认大额预分配。限制原始视频数量，首批预留约 100 GB 工程产物空间。

100 GB 仅为首批预算：六次各 100000 transition 若逐条保存双相机 observations 和 next_observations，未压缩图像约 118 GB，另有接管副本、数据集、视频和 checkpoint。P7b 启动前按实际文件格式重新核算磁盘。六次各 50000 外层循环、`cta_ratio=2` 合计约 600000 次 `agent.update`；用 P0/P5 的实际 batch、编码器和并发采样测吞吐后安排长实验，不能仅凭显卡型号承诺三天完成。

必须处理以下流程细节：

- Learner 和 actor 的 `--max_steps` 含义不同，分别是外层更新与环境 transition。`state.step` 也可能与外层编号不同，报告三者原值。
- `--seed` 同时初始化模型、采样和 actor 环境 reset 的 RNG，保存每个 episode 实际 seed；当前训练入口无 seed 的 `env.reset()` 要补齐。数据、训练、验证、最终评估使用互不重叠的 seed 清单。
- Learner 当前可能先跑完并在 `completion_timeout=180` 后退出。新 launcher 使用协调停止，或按明确上限设置 completion timeout；启动、无数据、退出均有超时和错误日志。不能让 actor 继续采集而 learner 已退出。
- 5 分钟联合验收要求持续采集并在期间分批更新/广播，记录每次 update 时间；不能让 learner 快速做完后 sleep 凑时间。分别报告进程存活时间、实际计算累计时间和联合活动覆盖时段，必要时按采样进度节流更新。
- 脚本纠正先验收数据路由：纠正进入 online 和 demo 两边；没有纠正的自主动作只进入 online。记录脚本专家可见的真值，报告名称为“自动专家纠正”。
- 真人人机接口用有界面 GLFW 输入事件，记录按下/松开/窗口焦点，不依赖全局键盘 hook。推荐 WASD 为 XY、R/F 为 Z，I/K、J/L、U/O 为三轴旋转，Shift 按住接管、Space 暂停、Esc 暂停退出；reset 只允许暂停时进行。
- 松开接管键恢复策略；窗口失焦清空键状态并暂停；接管命令与策略命令使用同一限幅。相机画面、当前模式、力和成功状态可见。
- P6 至少保存 20 个实际人工接管段（可跨 10～20 episode）；每段都能对齐动作、图像与 replay。自动测试可以注入输入事件验证代码，但不冒充真人完成。
- 正常停止：暂停 actor→确认待发送数据→刷新 buffer→保存 learner→写 manifest。恢复使用新 run id 关联旧 run；恢复模型/优化器和已确认 replay，不承诺与未中断运行逐位一致。持久化未发送队列若未实现，要明确恢复边界。

## 7. P7：评估设计与最终判定

新增独立评估入口：验证指定 checkpoint 存在；固定 reset seed 列表；关闭人工及自动接管；确定性策略；使用物理真值 `succeed`，不以累计 reward 代替成功。现有 RL eval 的无 seed reset、随机动作和 reward 计数不能直接用作最终对照。

| 对照 | 用途 | 公平性要求 |
| --- | --- | --- |
| 随机策略 / 自动专家 | 检查任务难度和理论可完成性 | 同一评估分布，专家特权输入单列 |
| BC | 示范监督基线 | 同一训练示范、encoder、观测与测试 seed |
| SAC + demo（无纠正） | 判断在线 RL 效果 | 与有纠正版本相同环境交互预算和更新预算 |
| SAC + demo + scripted correction | 可自动重复的接管机制对照 | 标出额外专家信息、纠正步数与数据量 |
| SAC + demo + human correction | 实际 HIL 演示与评估 | 单独记录人工时间/操作者/接管量，不冒充可精确复制的 scripted 对照 |

P7a 先完成单种子工程评估和归档，为接口与迁移诊断提供依据；P7b 的自动学习对照仍至少 3 个训练 seed（如 0、1、2），每个 checkpoint 在同一组 100 个未参与训练/调参的 reset seed 上评估。真人版本先完成一次有完整日志的训练及 100 回合无接管评估；需要统计性 HIL 对照时再补足 3 次独立真人运行。首轮与完整对照分别标记完成状态，不能用 P7a 替代 P7b 的统计结论。

报告成功率、95% 区间、每个训练 seed 结果、成功耗时、峰值力、超力/越界/卡滞/超时率、训练接管步占比、样本数和 wall-clock。另用独立范围评估 L2、相机/光照变化，不能合并成单个容易掩盖失败的数字。

新增迁移诊断：分别扰动孔座位姿、相机外参/照明和夹持偏置，报告相对 L1 的成功率变化。对同一 checkpoint 做图像遮蔽/替换只是分布外敏感性诊断，不能单凭这一项证明视觉贡献；若要作视觉能力结论，再用相同数据预算训练 state-only 对照。固定孔位的高成功率只证明该固定工装任务，实测 FR3 控制延迟和接触响应尚未覆盖时在报告中明确列出。

L1 自主成功率 **≥80%** 是首版工程目标，在线 RL 相较 BC 的提升是研究观察项；无显著提升时如实报告。未达目标时依次检查专家质量、动作/图像对齐、奖励误判、控制器和数据覆盖，再调训练预算；不通过缩小测试集或改成功定义获取“通过”。本结果不等同于原论文真机成功率或线束插接能力。

2026-09-27 更新：按用户要求止于 P7a，USB A/B 的 L1 单种子首轮已完成，未启动 P7b。
7 组各 100 回合、A/B 各 50，模型测试全部关闭接管；专家 100%、原分孔 BC 参考 88%、
共享 BC 7%，无纠正/脚本纠正/人工纠正后的三种 SAC 各 0%。共享策略未达 80% 工程目标。
12 个 seed 的腕部初始图像存在哈希差异，9 个已复现为 1–2 像素、最大 1 灰度级差异，
另 3 个未完整复现；机器人状态及场景随机量一致。统计未重跑或删减，渲染备注保留。
完整数据、限制和录像见 [P7a 报告](reports/sim/usb-p7-20260927/README.md)。

## 8. 要改哪些文件

以下均为待实施清单，不表示文件已经存在。

| 文件/目录 | 交付职责 |
| --- | --- |
| `environment/requirements-local.in`、`constraints-local-candidate.txt`、`requirements-local.lock.txt` | 本机候选与验收后锁定依赖；保留 server 基线 |
| `serl_robot_infra/nubelax_sim/{__init__,env,controller,task,intervention}.py` | Gym API、模型步进、笛卡尔控制、成功判定、脚本/真人输入 |
| `serl_robot_infra/nubelax_sim/assets/` | 固定版本 FR3、末端工具、孔座模型、相机、许可证和来源清单 |
| `serl_robot_infra/nubelax/policy_schema.py`、`configs/fr3_preheld/policy_schema.json` | 共用 `fr3-preheld-v1` 定义、显式状态切片、单位/颜色/坐标校验；不改变旧 Mock 协议 |
| `serl_robot_infra/nubelax/fr3_env.py`、`examples/experiments/fr3_preheld/config.py` | 真机 adapter、同契约 spec-only、遥操作与真实状态/成功判定；可纯离线导入 |
| `serl_robot_infra/robot_servers/fr3_server.py`、`configs/fr3_preheld/hardware_manifest.example.json` | 选定控制栈的 FR3 服务适配与部署配置模板；实时控制器依赖/补丁另存来源、版本和构建说明 |
| `examples/experiments/nubelax_sim/config.py`、`configs/*.json` | 冻结契约、L1/L2、奖励与训练配置；使用已有 JSON 解析即可 |
| `examples/experiments/mappings.py` | 注册新实验；必要时延迟加载真机配置，保证无硬件路径 |
| `scripts/verify_sim.py`、`tests/test_sim_env.py` | 模型/接触/坐标/颜色/seed/终止/接管/资源回收验收 |
| `scripts/verify_policy_contract.py`、`tests/test_policy_contract.py`、`tests/fixtures/fr3_policy_contract.json` | 两后端共用的离线标记值/方向/颜色/wrench 测试，包含非单位姿态和已知力臂 |
| `scripts/verify_fr3.py`、`docs/fr3-preheld-bringup.md`、`docs/reports/fr3/` | P8 分阶段验收、现场操作与失败恢复说明、实测报告；默认离线，不自动启用控制器 |
| `scripts/collect_sim_demos.py`、`scripts/evaluate_sim.py` | 独立 episode 采集、split 导出、固定种子评估和视频 |
| `examples/train_bc.py`、`examples/train_reward_classifier.py` | 显式数据路径、验证、最终 checkpoint、恢复与日志 |
| `examples/train_rlpd.py`、必要的 JAX 公共工具 | API 兼容、统一 TF 初始化、终止协调、明确计数；保持原算法 |
| `scripts/reproduce_sim.sh` | 验收编排、端口分配、进程清理、归档；不复制一套 SAC |
| `.gitignore`、`docs/reports/sim/` | 忽略大文件、发布小报告；按 run 唯一目录保存 |

新增 ignore 至少覆盖 `runs/`、生成数据、视频、checkpoint、`__pycache__/` 和安装产物，避免把模型权重/数据混入代码提交。模型源资产是否提交按其许可证和大小单独决定。

## 9. 实施后必须支持的执行命令

**本节是待开发 CLI 的验收契约，当前直接复制会因为入口/参数尚未实现而失败。** 实施时按这些接口落地并写 `--help`，交付时再将实际运行命令与报告绑定；不要把以下命令列为本次已运行。

```bash
# P2：仿真和 FR3 adapter 的共用契约，完全离线，不打开设备或加载 ROS。
python scripts/verify_policy_contract.py \
  --schema configs/fr3_preheld/policy_schema.json \
  --fixtures tests/fixtures/fr3_policy_contract.json \
  --run-dir runs/sim/contract-001

# P1/P2：渲染、物理与契约验证；run-dir 新建且不能覆盖旧结果。
python scripts/verify_sim.py --exp-name nubelax_sim --steps 1000 \
  --render-backend egl --run-dir runs/sim/physics-001

# P3：采集满足配额的独立 episode，设置总尝试上限，达不到配额返回非零。
python scripts/collect_sim_demos.py --exp-name nubelax_sim --provider scripted \
  --negative-mode near-miss \
  --successes 60 --failures 40 --max-attempts 500 --seed 42 \
  --output runs/sim/data-001 --split 0.70,0.15,0.15

# 分类器另采独立终态与近失样本；不复制示范终帧补足正例。
python scripts/collect_sim_demos.py --exp-name nubelax_sim --provider scripted \
  --dataset classifier --negative-mode near-miss \
  --successes 300 --failures 100 --max-attempts 2000 --seed 1042 \
  --output runs/sim/classifier-data-001 --split 0.70,0.15,0.15

# P4：扩展现有 BC 入口，显式隔离 train/validation。
python examples/train_bc.py --exp_name=nubelax_sim --seed=0 --train_steps=1000 \
  --demo_path=runs/sim/data-001/bc_train.pkl \
  --validation_path=runs/sim/data-001/bc_validation.pkl \
  --bc_checkpoint_path=runs/sim/bc-001 --debug

# P4：从 split manifest 定位不同集合；150 表示起步 batch 更新数，按验证曲线扩充。
python examples/train_reward_classifier.py --exp_name=nubelax_sim \
  --data_manifest=runs/sim/classifier-data-001/classifier_manifest.json \
  --checkpoint_path=runs/sim/classifier-001 --batch_size=64 --num_epochs=150

# P5：编排器检查数据、先起 learner，再起 actor，协调完成与清理。
bash scripts/reproduce_sim.sh --phase rl-smoke --exp-name nubelax_sim \
  --demo-path runs/sim/data-001/bc_train.pkl --reward-mode oracle \
  --actor-steps 10000 --learner-iterations 1000 --min-wall-seconds 300 \
  --run-dir runs/sim/rl-smoke-001

# P6：同一个编排器以窗口模式启动 actor；真人按键产生接管记录。
bash scripts/reproduce_sim.sh --phase hil --exp-name nubelax_sim \
  --demo-path runs/sim/data-001/bc_train.pkl --intervention keyboard \
  --reward-mode oracle --actor-steps 10000 --learner-iterations 1000 \
  --run-dir runs/sim/hil-001

# P7b：吞吐/磁盘验收后，同等预算运行三个训练 seed 的自动对照。
for intervention in none scripted; do
  for seed in 0 1 2; do
    bash scripts/reproduce_sim.sh --phase train --exp-name nubelax_sim \
      --seed "$seed" --intervention "$intervention" --reward-mode oracle \
      --demo-path runs/sim/data-001/bc_train.pkl \
      --actor-steps 100000 --learner-iterations 50000 \
      --run-dir "runs/sim/train-${intervention}-${seed}"
  done
done

# P7：以一个正式模型为例；其余模型同样评估。采用固定最终外层编号，
# 若用 validation 选最佳则另存选择依据，禁止根据 test 挑 checkpoint。
python scripts/evaluate_sim.py --exp-name nubelax_sim --agent sac \
  --checkpoint-dir runs/sim/train-scripted-0/checkpoints --checkpoint-step 49999 \
  --seeds-file runs/sim/data-001/eval_seeds.json --episodes 100 \
  --deterministic --intervention none --termination oracle --output runs/sim/eval-001

# P8 准备：只检查配置与离线适配；报告未填的现场参数，不声称硬件已验收。
python scripts/verify_fr3.py --mode offline \
  --hardware-manifest configs/fr3_preheld/hardware_manifest.example.json \
  --run-dir runs/fr3/offline-001
```

`reproduce_sim.sh --phase all` 最终顺序为：本机基线→物理/共用契约验证→采集与切分→BC→分类器→oracle RL 冒烟→首轮评估→归档。真人接管单独交互阶段运行，不让无人值守复现脚本无限等待键盘。正式长训练、迁移诊断与 learned-reward 对照由显式参数启用，避免一次冒烟命令意外启动数天任务。P7a 的单种子训练使用上面训练命令选一个 seed；P7b 再补齐其余运行。

`verify_fr3.py` 默认 `offline`，该模式校验模板结构/转换逻辑并列出现场待办；`read-only` 模式须显式给出部署配置，仅读取真实状态和图像。会运动的遥操作、标定和控制器启动命令在 P8 选定控制栈后写入现场文档，不在 `reproduce_sim.sh --phase all` 中调用；当前不会因为运行仿真验收而自动连接或驱动 FR3。

分类器奖励试验使用 `--reward-mode classifier --classifier-checkpoint runs/sim/classifier-001`，同时记录确切 checkpoint 编号、阈值和 SHA；缺模型直接报错，不能静默回退 oracle。所有仿真最终评估强制统一的 oracle 终止和真值成功标准，训练期奖励配置随 checkpoint 保存；真机评估按第 11.3 节冻结的现场判据执行。

## 10. 归档、失败定位与真机衔接

每次运行使用唯一 run id，保留 Git HEAD 与 dirty diff、源码 SHA、依赖锁定、模型及相机配置、所有 seed、数据 split、UTC 开始/结束、单调时钟耗时、物理时间、首次编译与更新耗时、计数和终止原因。大产物放被忽略的 `runs/sim/<id>/`，小报告放 `docs/reports/sim/<id>/`；归档必须包含实际 checkpoint/数据或可下载的完整配套包及 SHA，不能只交付指向旧 `/tmp` 的清单。

验收包括：新进程恢复模型和优化器；episode 前后图像对应；接管分流；正常退出保存尾部；模拟进程中断后从最后确认点恢复；另一工作目录能按 manifest 读回。只有模型恢复成功时不得宣称分布式原子恢复已实现。

| 失败现象 | 优先处理 |
| --- | --- |
| JAX import 成功但卷积/update 失败 | 检查 Blackwell 对应 CUDA/cuDNN/XLA、包版本和 GPU 日志，回到 P0 |
| EGL 无窗口时失败 | 检查 NVIDIA EGL 动态库及导入前的后端设置；OSMesa 可用于功能定位，性能结果另列 |
| 画面动但无接触力、插销穿墙 | 检查碰撞分组/孔座凸体、执行器控制、子步与接触参数；P1 不通过 |
| 专家也无法稳定成功 | 先修模型、控制和成功判定；暂停批量数据和 RL |
| 训练 loss 降低但 rollout 失败 | 先查动作定义、颜色/字段顺序、实际执行命令、数据覆盖与评估 seed |
| 分类器近失状态误报 | 补充浅插/孔外/遮挡负样本，重新校准；继续用 oracle 模式训练 |
| 人工窗口正常但接管数据不入 demo | 检查 `intervene_action` 时机、执行动作及队列路由；P6 不通过 |
| 本机或训练进程中断 | 保存失败日志，恢复已确认数据；缺失产物不能标通过 |

归档同时保存 `fr3-preheld-v1`、模型修订、工具/相机/工装配置与控制器参数；真机数据另存 `runs/fr3/<id>/`，以 backend 和任务版本区分。P8 复核 P2 已冻结的契约，若实测迫使修改配置或 schema，则保留旧版并更新数据/模型兼容检查。真实与仿真指标分开报告，不能把仿真 oracle 成功或恢复能力记为 FR3 现场验收。

## 11. P8：FR3 预夹持真机迁移与验收

### 11.1 进入条件与复用边界

本阶段目标是让同一套 HIL-SERL 训练、采集和接管流程在 FR3 上成立。P0 起可并行准备控制栈与适配代码，P2 后可验证真机接口；在线训练还需 P5/P6 软件闭环和下面 R0～R3 通过。P7b 长实验不是现场接入的前置条件。

无真机时只交付 adapter、离线契约测试、控制机安装说明和待验收清单，R0～R5 的现场项均标记“待真机验证”。FR3 本体、夹爪/工具、相机、控制机、工装与标定都已就绪时，可把首周跑通真机采集与小规模 HIL 作为工程目标；驱动迁移、缺件和现场准备另计，不承诺首周达到稳定自主成功率。

### 11.2 分阶段现场验收

| 阶段 | 操作与交付 | 通过条件 |
| --- | --- | --- |
| R0 控制端就绪 | 登记实物/系统版本与 FCI；部署选定驱动/控制器；核对 FR3 描述、关节名、工具载荷和工作空间；先完成现场停止与限位验收 | 版本/构建记录齐全；底层停止、通信失联和故障恢复行为有记录；未通过前不运行策略动作 |
| R1 标定与自由空间动作 | 先只读状态/图像；标定 TCP、工具、相机、工装基准和力零点；低速遥操作核对六轴方向、幅度、参考限幅及保持 | 19 维语义/RGB/时序与 P2 契约一致；至少 100 个受控小步命令的观测、接纳命令和实际运动可对齐；报告周期/延迟/抖动、跟踪误差、空载力和停止响应 |
| R2 预夹持接近与复位 | 核对夹持偏置；由操作者监督接近、低速接触、插入、回撤和重置；比对仿真控制响应 | 至少 20 个完整遥操作回合均有记录，包含成功及可控浅插/未对准案例；无未处理的限位/过力事件；回撤和复位可重复；冻结现场任务与判定阈值 |
| R3 真机数据与基线 | 起步采集 20～50 条成功示范及真实浅插/近失负例；按 episode 切分；训练真机 BC 与奖励基线 | 独立 rollout、误报/漏报与失败类型报告；示范配额仅为起步，按覆盖补采；奖励与终止信号通过现场检查，不能用仿真分类器测试成绩代替 |
| R4 小规模在线 HIL | 复用 learner/actor，逐步增加交互预算；记录真实接管、参数同步和停止/恢复 | 有至少 20 个实际接管段；动作进入 online/demo 的证据完整；全程可暂停/终止并保存数据；独立区分策略失败、接管与基础设施故障 |
| R5 无接管评估 | 在冻结工装和扰动范围内，按预先生成的初态清单完成 100 回合；报告真实成功、耗时、峰值力和失败原因 | 首版自主成功率目标 ≥80%，附样本数和 95% 区间；接管回合不计自主成功；未达标如实记录，不能改成功定义或删掉失败回合 |

R1 的位置/姿态精度、状态新鲜度和控制响应容差须在动作验收前依据实际间隙、工具与传感器能力写入配置；不能用旧文档的通用毫米级标定门槛直接证明亚毫米插孔可行。真机随机 seed 用于生成可执行的初态/工装清单，保留每回合实际测得的初态；不声称真实物理过程能逐位复现。

### 11.3 真实成功、停止与复位

- 插入成功依据现场可测信号定义：标定后的深度/位姿、视觉到位、力状态，以及工装实际提供的到位开关或连通信号。记录各信号来源与测量精度；不能假设真机拥有 MuJoCo 的精确 tip/接触真值。若当前传感器无法可靠区分浅插和成功，先补测量/工装或保留人工评估，不宣称自动奖励已可用。
- 单帧分类器只承担经过验证的视觉判据；保持时间由状态机计时，力/空间限制由控制端执行。分类器输出、任务 `succeed` 与底层停止分别记录，不直接复用“分类器为 1 就同时 done/succeed”的旧逻辑。
- 力、速度、参考误差、工作空间与停止时限使用 FR3、工具和现场工装确认后的参数；计划中的 10 N、0.2 mm 和 15 mm 仅是圆柱仿真候选。真实故障应锁存并经操作者按恢复流程处理，不能沿用每条位姿命令自动清错后继续的行为；Python/Gym 的 `terminated` 不能替代底层停止。
- 插入失败后先停止，再按已验证路径回撤；reset 不得穿过孔壁或把仿真 `qpos` 复位等同真机复位。第一版允许操作者在暂停状态恢复预夹持和工装，不学习抓取；夹持滑移、重夹次数和人工复位时间纳入报告。成功后同样需要真实回撤与状态检查。
- 真机负例优先采集浅插、未对准、停在孔外等受控状态；不为了凑仿真的过力/卡滞配额而主动制造危险碰撞。故障注入优先离线或无运动验证，现场动作遵循已冻结的停止机制。

### 11.4 权重迁移的对照与完成判定

默认真机路线为真实示范 + 新初始化 SAC + 人工接管；BC 仍是独立基线。仿真 SAC 初始化作为可选对照，须先核对 schema、模型结构、动作尺度/周期、相机和工具配置，并明确恢复哪些参数、是否重置优化器/critic，不做隐式的 BC→SAC 转换或无记录的完整训练状态恢复。两种初始化的比较使用相同真机示范、交互/更新预算和独立评估条件；额外人工接管量单独报告。

真实 replay 首轮只包含真实 transition；若后续研究混合仿真数据，另设实验并标记来源。RGB/标定/控制器不匹配、仿真初始化表现较差时，先采用真机基线继续闭环，同时保留诊断记录，不把仿真权重迁移成功作为开展真实学习的必经条件。

R4 通过只能报告“FR3 在线 HIL 闭环完成”；R5 达标后才能报告“该 FR3 预夹持工装范围内的自主插入达到工程目标”。抓取、带键连接器方向对齐、柔性线缆牵拉、锁止和电气连通，只有实际任务版本包含且单独验收过才进入能力声明。

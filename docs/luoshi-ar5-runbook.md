# 珞石 AR-5 双臂：采集、接管、训练与恢复

本轮新增桌面固定母口模式：`init --layout table_fixed_left`，默认桌高 0.72 m；右臂在策略、人工接管和 `r` 复位中均保持目标，12 维实际执行动作的后六维为零。布局/桌高/mask 进入数据契约，必须新建数据和 run。完整命令、现场优先级与离线验收见[最新桌面三天计划](../../FACET/docs/rokae-ar5/hardware.md)。缺省 `dual_preheld` 保留原双臂行为。AG165 与仓库 AG160 型号差异待铭牌确认，不能以本文旧记录代替本轮现场核对。

2026-10-25 更新：夹爪型号已由用户更正为 **AG-160-95-W-S**；两腕 D405、连接件上方固定 ZED Mini。参阅 [总目录](luoshi-work-index.md)、[CAD/相机与扩大训练](reports/luoshi/cad-cameras-20261025/README.md)、[三轮复查后的实机计划](reports/luoshi/cad-cameras-20261025/05-hardware-plan-audit.md)。候选外参不能用作实测标定；接触控制、双 TCP 距离阈值、真实奖励仍须现场核对。

本入口支持双臂预夹持的 `insert` / `unplug` 任务。程序入口是 [`scripts/luoshi_hil.py`](../scripts/luoshi_hil.py)，配置模板在 [`configs/luoshi_dual_hil/`](../configs/luoshi_dual_hil/)。原有 FR3 环境、实验名、数据入口和 checkpoint 保留；新任务使用独立的 `luoshi_dual_hil` 实验和 `luoshi-dual-hil-v1` 数据契约。仿真 small-CNN checkpoint 不直接用于本实机 CLI。

目前的 `synthetic` 后端用于验证数据和训练软件链路，**没有 AR-5 刚体、接触、夹持动力学仿真**。本文中的离线检查、mock 轨迹和训练恢复验证均不能证明实机可运行或插拔成功。本次开发没有连接或移动真实机器人、夹爪、相机或鼠标；现场验收仍须按后面的顺序执行。

2026-10-24 当前构型已按用户照片改为中央立柱，安装高 1.3 m、双基座间距 8 cm。进度、三天计划、数据/checkpoint 与视频统一从 [珞石工作总目录](luoshi-work-index.md) 查看。[72 cm 桌面母口实验](reports/luoshi/table72-20261024/README.md)已完成 BC→SAC、脚本接管采集和自主 rollout；[旧双臂分置实验](reports/luoshi/mujoco-20261024/README.md)保留为历史结果。独立入口 [`scripts/luoshi_mujoco.py`](../scripts/luoshi_mujoco.py)使用官方 W4C4A2 候选模型、近似固定 AG-165-90 和独立数据域，W4C1C5 对应关系与真实夹爪参数待标定，不能把其 checkpoint 直接当实机已验策略。[P0 配置草稿与数据契约检查](reports/luoshi/preflight-20261024/README.md)已完成，现场设备仍待验收。

## 1. 环境和一次完整的离线检查

从仓库根目录运行，使用现有 `hilserl` Python 3.10 环境：

```bash
conda activate hilserl
python --version
export PYTHONPATH="$PWD/serl_robot_infra:$PWD/serl_launcher:$PWD/examples"
export XLA_PYTHON_CLIENT_PREALLOCATE=false

bash scripts/luoshi_python.sh scripts/luoshi_hil.py --help
python scripts/verify_luoshi_hil.py --help
python -m unittest discover -s tests -p 'test_luoshi*.py' -v
```

已有验收环境不需要重装依赖。只有首次建立环境时才按 [本地 Python/CUDA 基线](../environment/README-local.md) 使用对应锁定依赖；不要在已验环境重复运行原 `serl_launcher/requirements.txt`，其中旧 SciPy 固定版本会改变当前已验组合。安装好锁定依赖后，如需重新登记 editable 包，可以运行 `python -m pip install --no-deps -e ./serl_launcher -e ./serl_robot_infra`，不重新解析依赖。

实机串口需要 `pyserial==3.5`（已加入 package 依赖），腕相机需要 RealSense Python SDK，场景相机需要 ZED SDK/Python binding，SpaceMouse 需要现有 HID 权限与依赖。使用厂商提供、与现场固件兼容的 xCore SDK **CPython 3.10** 扩展；不要把 SDK 二进制、地址、序列号或生成数据提交进源码。训练使用 `resnet-pretrained`，首次运行需准备相应权重缓存和可用的 JAX 后端。

下面的 CLI 命令统一经 [`scripts/luoshi_python.sh`](../scripts/luoshi_python.sh) 启动。脚本默认读取 Git 忽略的 `configs/local/ar5-runtime.env`，也可用 `LUOSHI_RUNTIME_ENV` 指向另一个可信本地环境文件；优先使用其中的 `LUOSHI_PYTHON`，否则使用已激活 Conda 环境/PATH 中的 Python，并要求 CPython 3.10。它只设置本进程的导入路径和动态库，不连接硬件、不赋予 `--execute` 权限。没有本地配置时，激活正确环境仍可进行不依赖外部 SDK 的离线检查。

下面一条命令完成 mock 采集、导出、真实 BC/SAC 参数更新、两种 checkpoint 回放检查、BC 续训和 SAC 双 buffer 续跑；仅打开软件替身，不打开硬件：

```bash
LUOSHI_OFFLINE_RUN="runs/luoshi_hil/offline-$(date +%Y%m%d-%H%M%S)"
python scripts/verify_luoshi_hil.py --output "$LUOSHI_OFFLINE_RUN" --training --resume
```

检查输出目录中的 `report.json`、分阶段 `*.log`、`bc/report.json`、`bc-resumed/report.json`、`rl/actor_summary.json`、`rl/learner_summary.json` 和 `eval-*/evaluation.json`。不加 `--training --resume` 可以只检查采集/导出。输出目录必须是新的；不要通过清空既有实验来重新运行检查。

持续运行检查单独执行，默认累计至少 30 分钟有效 transition 时间，回合间的磁盘核对不计入该时长：

```bash
LUOSHI_SOAK_RUN="runs/luoshi_hil/soak-$(date +%Y%m%d-%H%M%S)"
python scripts/soak_luoshi_hil.py --output "$LUOSHI_SOAK_RUN" --seconds 1800
```

它循环执行双臂 policy/human/hold、切换选中臂、成功/失败标注、原始日志核对及成对 buffer 提交；报告 20 Hz 间隔的 p95/p99、每步采样的写入队列最大占用和精确数据计数。它不启动网络训练或真实相机，合成图像的带宽不等于现场 RGB/深度采集负载；现场仍需至少 10 分钟独立记录。完整运行保留原始数据与 replay，预留数十 GB 空间。

## 2. 分步 mock 采集、预览和导出

以下目录名用于一次独立演练，重复时换新名字。`init` 不覆盖配置；`export`、BC 和 evaluation 不覆盖已有输出。

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py init --backend synthetic --task insert --output configs/local/ar5-mock.json
bash scripts/luoshi_python.sh scripts/luoshi_hil.py check --config configs/local/ar5-mock.json
bash scripts/luoshi_python.sh scripts/luoshi_hil.py collect --config configs/local/ar5-mock.json --scripted --episodes 4 --output runs/luoshi_hil/mock-demos
bash scripts/luoshi_python.sh scripts/luoshi_hil.py summary --episodes-dir runs/luoshi_hil/mock-demos
bash scripts/luoshi_python.sh scripts/luoshi_hil.py export --episodes-dir runs/luoshi_hil/mock-demos --output runs/luoshi_hil/mock-dataset --validation-episodes 1 --test-episodes 1 --allow-synthetic
```

选择一条已保存回合，检验 transition 并生成三相机/动作/人工接管预览 PNG：

```bash
python - <<'PY'
from pathlib import Path
import subprocess
import sys

episode = sorted(Path('runs/luoshi_hil/mock-demos').glob('*/session.json'))[0].parent
subprocess.run([sys.executable, 'scripts/luoshi_hil.py', 'inspect', str(episode),
                '--allow-synthetic', '--preview', 'runs/luoshi_hil/mock-preview.png'], check=True)
PY
```

`--allow-synthetic` 仅用于合成数据诊断。mock 与实机数据的 backend/标定/任务契约不同，不能混成同一个数据集或训练 run。`inspect` 验证相邻观测、时序、动作回执和实际执行动作，不只检查文件可读。

## 3. 分步 BC、SAC、恢复和 checkpoint 回放

以下命令接上面的 mock 数据。在实机数据上训练时，替换为经过审核的实机配置和实机导出目录，并另建 run；不要复用 mock run。

### BC 和精确恢复

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py bc --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --run-dir runs/luoshi_hil/mock-bc --steps 2
bash scripts/luoshi_python.sh scripts/luoshi_hil.py bc --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --run-dir runs/luoshi_hil/mock-bc-resumed --steps 3 --resume-from runs/luoshi_hil/mock-bc/checkpoints/step_00000002
bash scripts/luoshi_python.sh scripts/luoshi_hil.py evaluate --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --checkpoint runs/luoshi_hil/mock-bc/checkpoints/step_00000002 --output runs/luoshi_hil/mock-eval-bc --episodes 1 --scripted
```

`--steps` 是目标累计更新数；从 2 恢复到 3 只追加一次更新。BC 恢复要求精确的 `step_XXXXXXXX` 目录且目的 run 必须是新目录。恢复的是参数、优化器、模型 RNG 和数据采样 RNG；报告核对还原后的动作和下一次更新。实际最终 checkpoint 路径以 `report.json` 的 `final_checkpoint` 为准。

### SAC / HIL：两个终端

终端 A 先启动 learner；终端 B 使用同一配置、数据集、run 和端口启动 actor。两个终端都先激活同一环境并进入仓库根目录。

```bash
# 终端 A
bash scripts/luoshi_python.sh scripts/luoshi_hil.py learner --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --run-dir runs/luoshi_hil/mock-rl --steps 3
```

```bash
# 终端 B
bash scripts/luoshi_python.sh scripts/luoshi_hil.py actor --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --run-dir runs/luoshi_hil/mock-rl --steps 24 --scripted
```

默认 trainer/broadcast 端口为 `5588`/`5589`。若已有任务占用，两个终端同时指定相同的 `--trainer-port`、`--broadcast-port`；跨机器的 `--learner-host` 由部署环境提供。actor 的 `--steps` 指 transition 数，learner 的 `--steps` 指累计更新循环目标，两者不是同一计数。

两进程都正常退出后，在同一个 run 上恢复：

```bash
# 终端 A
bash scripts/luoshi_python.sh scripts/luoshi_hil.py learner --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --run-dir runs/luoshi_hil/mock-rl --steps 5
```

```bash
# 终端 B
bash scripts/luoshi_python.sh scripts/luoshi_hil.py actor --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --run-dir runs/luoshi_hil/mock-rl --steps 32 --scripted
```

检查持久化双 buffer 和指定 SAC checkpoint 的评估：

```bash
python - <<'PY'
import json
from luoshi_env.replay import audit_buffers
print(json.dumps(audit_buffers('runs/luoshi_hil/mock-rl'), indent=2))
PY
bash scripts/luoshi_python.sh scripts/luoshi_hil.py evaluate --config configs/local/ar5-mock.json --dataset runs/luoshi_hil/mock-dataset --checkpoint runs/luoshi_hil/mock-rl --checkpoint-step 4 --output runs/luoshi_hil/mock-eval-sac --episodes 1 --scripted
```

SAC 的 checkpoint 名是从 0 起算的循环号，所以上面累计 5 次对应 `checkpoint_4`；以 learner summary 为准。SAC 恢复沿用最新 checkpoint 和已经提交的 replay，不会还原机器人现场姿态或未提交的瞬时通信状态。每个新实机会话仍从 READY 和人工复位开始。当前 CLI 用 BC 演示预训练得到的策略单独评估，SAC 用初始演示与在线经验训练；**没有实现将 BC 权重自动灌入 SAC 的桥接参数**。

评估使用独立新目录，不写训练 buffer。`evaluation.json` 分开记录自主成功、接管后成功、失败/中止以及尝试次数；人工接管后完成的任务不算自主成功。synthetic 的 scripted 成功只代表脚本标签。

## 4. 实机配置与离线 SDK 检查

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py init --backend ar5 --task insert --output configs/local/ar5-insert.json
bash scripts/luoshi_python.sh scripts/luoshi_hil.py check --config configs/local/ar5-insert.json
```

模板故意保留 `unreviewed`、空 SDK hash、空相机序列号和未验证夹爪协议，不能直接执行。部署信息放在 Git 忽略的 `configs/local/` 和环境变量中。本机 `configs/local/ar5-runtime.env` 提供下列变量，由启动脚本自动导出给子进程；不要覆盖已经存在的文件，不把真实值复制到文档或源码：

| 环境变量 | 用途 |
| --- | --- |
| `LUOSHI_PYTHON` | 可选：已验 `hilserl` CPython 3.10 解释器路径 |
| `LUOSHI_VENDOR_DIR` | 可选：隔离安装的 Python SDK 根目录，其下应能找到 `pyzed` 等包 |
| `LUOSHI_LIBRARY_PATH` | 可选：匹配 SDK 所需的其他动态库目录，以冒号分隔；保留已有 `LD_LIBRARY_PATH` |
| `ZED_DIR` | 可选：ZED SDK 根目录；启动器把其 `lib` 加入动态库查找路径 |
| `LUOSHI_SDK_PATH` | 与 Python 3.10 ABI 匹配的 `xCoreSDK_python` 扩展目录 |
| `LUOSHI_LOCAL_HOST` | 控制主机网卡地址 |
| `LUOSHI_LEFT_HOST`、`LUOSHI_RIGHT_HOST` | 两个不同的机器人控制器地址 |
| `LUOSHI_LEFT_GRIPPER_PORT`、`LUOSHI_RIGHT_GRIPPER_PORT` | 两个独立物理串口的稳定设备路径 |

本机已有的 ZED Python 包采用项目隔离安装，普通 `python` 不一定能导入；本次只在新建的忽略配置中登记了现有解释器、vendor 和动态库路径，没有重装 SDK，也没有填写机器人地址。通用脚本没有写死 FR3 数据目录。另一台机器须按实际 SDK 安装位置配置这些值；源码不包含这些外部库。CLI 的 BC/learner/actor 子进程会保留传入的 vendor `PYTHONPATH`。

在启动机器人前，只导入依赖，确认同一解释器能加载相机/HID/串口库；这条命令不构造相机或枚举设备：

```bash
bash scripts/luoshi_python.sh -c 'import serial, easyhid, pyrealsense2, pyzed.sl; print("SDK imports passed; no hardware opened")'
```

模板的三路图像语义是 `left_wrist` / `right_wrist` 两台独立 RealSense，以及 `scene` 一台 ZED 的左目 RGB；不是把 ZED 左右目当成两台腕相机。相机序列号请填字符串，ROI 使用对应语义键，格式为原图像素 `[x0,y0,x1,y1]`，上界不包含在裁剪内。单鼠标是默认配置；若改为双鼠标，必须同时增加 `teleop.device_path_envs={"left":"LUOSHI_LEFT_MOUSE_PATH","right":"LUOSHI_RIGHT_MOUSE_PATH"}`，在本地环境文件中给出两个不同 HID 设备路径。当前适配器支持已用的双按钮 Wireless/接收器布局，其他型号需另外核对。实机 teleop/collect/actor/evaluate 必须在带 stdin TTY 的交互终端运行。

用厂商交付记录核对 SDK 后，打印本地扩展 hash，填入私有配置的 `driver.sdk_sha256`；同时记录 `driver.expected_sdk_version`。下面只读取本地文件：

```bash
bash scripts/luoshi_python.sh - <<'PY'
import hashlib
import os
from pathlib import Path
import sys
import sysconfig

assert sys.version_info[:2] == (3, 10), 'Use the hilserl CPython 3.10 environment'
extension = Path(os.environ['LUOSHI_SDK_PATH']) / ('xCoreSDK_python' + sysconfig.get_config_var('EXT_SUFFIX'))
print(extension.name)
print(hashlib.sha256(extension.read_bytes()).hexdigest())
PY
```

填写 hash 后，离线验证载入的是被固定的扩展与版本：

```bash
bash scripts/luoshi_python.sh - <<'PY'
import json
from pathlib import Path
from luoshi_env.arm_driver import verify_sdk

config = json.loads(Path('configs/local/ar5-insert.json').read_text())
sdk, info = verify_sdk(config['driver'])
print(info)
print('ArRobot available:', hasattr(sdk, 'ArRobot'))
print('local model available:', hasattr(sdk.model, 'xmateModel_1_7'))
PY
```

这一步只导入 SDK 并检查接口存在，没有构造 `ArRobot` 或建立机器人连接。接口存在不保证现场 AR 固件支持该模型。实机 `prepare` 会检查实际左右型号、7 轴、已开启的软限位、静止状态、SDK 本地 FK 与控制器 flange 位姿的一致性，以及 Jacobian 的数值一致性；不匹配即拒绝启动，不回退到 Franka 或其他机器人的运动学。当前姿态检查仍不足以证明整个工作区模型正确，必须另外完成低速轨迹检验。

完成下面的现场审核后，再填写 `calibration_status=reviewed`、唯一 `calibration_id`、`hardware_review_reference` 和 `driver.reviewed=true`，然后运行：

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py check --config configs/local/ar5-insert.json --live
```

`check --live` 仍然是纯配置检查，不打开设备、不上电、不初始化夹爪，也不能替代首次实机验收。

### 必须补齐的现场信息

- 实际左右 AR-5 型号/固件、SDK 版本与来源；核对模板中的左右型号字符串、7 轴和本地运动学能力。
- 机械安装、左右 `world_T_base`、含 AG 夹爪和夹指的 `flange_T_tcp`、工具质量/质心、控制器安全与软限位。观测和 driver 的基座变换必须一致。模板中的变换和工作区只是示例。
- 每侧 TCP 工作区、速度/加速度/单步/跟踪误差限制和最小 TCP 间距。代码检查实测 TCP、Cartesian 目标及各次 ServoJ 关节目标经 FK 得到的 TCP 是否在边界内；这些离散点检查不覆盖两次目标之间的连续路径或扫掠体积，也不是整臂自碰、双臂碰撞或环境碰撞检测。现场审核必须涵盖整臂与工具的运动范围，并保留控制器保护与保守隔离区域。
- 三台相机的唯一序列号、USB/网络带宽、实际安装、ROI 和标定；检查腕相机左右没有互换。策略输入是每路 `128×128` RGB，原始流按 `save_raw` 配置保存。
- SpaceMouse 数量、设备与左右映射、按钮编号、各轴顺序/符号/增益，以及输入坐标系到各机械臂 base 的 `base_R_input`。初期用 `teleop.mode=translation` 和较小增益逐轴验证，旋转另验。
- **AG-165-90 精确型号和固件的协议依据**、接线/供电、串口参数/从站号、开闭目标、力设置、初始化扫动空间、掉落反馈；如要以米表示开度，还要单独标定。详见 [AG-165-90 接入说明](luoshi-ag16590.md)。
- 任务成功/失败标准、人工复位方式、起始位姿范围和独立 validation/test 回合。插入与拔出使用不同 `task`/`task_version`、数据目录和 run。

大寰公开 AG V2.6 手册列出的是 AG-160-95 / AG-105-145，尚未取得现场 AG-165-90 的专用协议证据。只有核对适用性并填写 `protocol_verified=true` 和 `verification_reference` 后，现有协议才能用于现场；不能为了通过检查直接改 true。本实现直接使用主机串口 Modbus RTU。若夹爪接珞石末端 RS485，则仍需实现和验证对应透传/网关，不能把机器人 IP 当串口。**同一物理总线共挂两只夹爪暂不支持**，即使从站号不同也拒绝两个独立实例抢占同一串口（含符号链接别名）。

夹爪的 0–1000 是实测位置比例，不是毫米；力值是百分比设置，不是实测接触力。没有可核验的速度寄存器，当前不支持速度设置。写目标 ACK 不等于运动完成；后台持续检查新反馈、开始变化、到位/夹住和稳定时间，超时/掉落/不确定回执会锁存失败，禁止自动重发。

## 5. 首次实机验收顺序

1. 完成配置和物理审核，在控制器侧确认急停/停止和安全区域。由操作员显式设置已上电、自动模式且静止 idle；程序不会替操作员上电、切自动模式、设 payload 或修改安全限位。控制器状态不满足会在 prepare 被拒绝。
2. 启动下面的 `teleop --execute`，先停在 READY，检查只读连接、相机和夹爪反馈。`prepare` 不启用 ServoJ、不自动夹爪初始化。任何型号/FK/协议/反馈错误先关闭会话查因，不放宽阈值掩盖问题。
3. 在回合外选择 `1` / `2`，对未初始化的一侧显式按 `i`。初始化会扫动，须先清空其运动范围；等待完成，再分别验证 `o` / `c`、实测位置、夹住/掉落以及日志。已初始化时不重复发 `i`。故障后检查现场状态再新开会话，不自动开爪。
4. 用 `r` 进入回合外复位遥操。开始/切臂前松使能键并回中，先单臂逐轴短小位移，另一臂保持；核对正负方向、单位、TCP、相机、软边界和松键保持，再验证旋转。`r` 结束复位。复位段不进入训练样本。
5. 两臂分别验证后再验证双臂短动作、停止按钮、空格保持、`t` 接管和 `p` 交还。检查控制器实际运动和日志是否对应；低速轨迹需覆盖准备使用的区域。不要把 SDK send 返回解释成控制器已跟踪到位。
6. 采少量短的成功/失败 demo，退出后 `summary`、`inspect --preview`、`export` 检查，确认左右图像和动作、时序/重复帧标记、标签与来源正确；再开始批量采集。
7. 用新实机演示训练和验证 BC，再做限定范围、可随时接管的 rollout。验证一次人工接管后的双 buffer 提交和一次停止重启恢复后，才进入持续 HIL 训练。不要将 FR3 checkpoint 或 synthetic 诊断策略直接用于实机。

软件 stop/退出会尝试停止双臂并检查停止反馈；若报告未确认停止，先使用现场控制器停止/急停并检查状态。`close()` 不自动松爪，夹爪协议未提供已核实的独立停止命令。键盘和鼠标软件控制不代替硬件急停。

未确认停止时，driver 会保留端点所有权并在系统临时目录下写入 `hil-serl-luoshi-<uid>/<端点字符串的 SHA256>.lock.unconfirmed`（通常位于 `/tmp`）。退出或重启进程不会自动清除它，新会话会被拒绝。必须先由现场操作员核对两臂实际停稳、控制器状态并解决原故障，再人工清除已核对端点对应的 marker；不要批量删除锁文件来绕过联锁。正常、已确认的停止不创建该 marker。

## 6. 实机操控、demo、rollout 和接管

以下命令会连接硬件，须在上一节条件满足后由现场操作员执行。`teleop` 用于检查，产生的回合不能作为初始 BC demo 导出：

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py teleop --config configs/local/ar5-insert.json --execute --episodes 1 --output runs/luoshi_hil/real-teleop
```

| 输入 | 行为 |
| --- | --- |
| `1` / `2` | 选左/右臂；单鼠标运动时切换要求回中、松使能键，切换当帧双臂保持 |
| 鼠标使能键（默认 index 1） | 先松再按住才允许人工动作；触发双臂接管，释放后保持人工模式 |
| 鼠标停止键（默认 index 0） | 停止/中止当前会话；必须现场核对按键映射 |
| `t` | 锁存人工接管整个双臂策略；单鼠标未选中的臂保持 |
| `p` | 松使能键、回中后交还双臂策略；collect/teleop 中不交还 |
| 空格 | 双臂保持并锁存人工模式；不会自动恢复策略 |
| `s` | READY 开始回合；两夹爪必须已初始化、静止且反馈有效 |
| `r` | 仅回合外进入/结束人工复位 |
| `i` / `c` / `o` | 仅 READY 对所选夹爪显式初始化/闭合/打开；等待反馈完成再 `s` |
| `y` / `f` | 结束回合并人工标记成功/失败；终帧不再发送额外策略位移 |
| `x` / `q` | 废弃当前回合/停止退出；未完整标注回合不导出 |

当前 v1 是**预夹持、回合内夹爪固定**：在 READY 摆好物体并夹持后按 `s`。回合内 `c/o` 被拒绝，`i` 不派发；若要学习开闭夹爪，必须扩展 action、schema 和训练链路，不能私自把夹爪动作塞进当前 12 维动作。

采集 40 条成功示范；失败仍留作审计，会继续采直到达到成功数或操作员退出：

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py collect --config configs/local/ar5-insert.json --execute --successes 40 --output runs/luoshi_hil/real-demos-v1
bash scripts/luoshi_python.sh scripts/luoshi_hil.py summary --episodes-dir runs/luoshi_hil/real-demos-v1
bash scripts/luoshi_python.sh scripts/luoshi_hil.py export --episodes-dir runs/luoshi_hil/real-demos-v1 --output runs/luoshi_hil/real-dataset-v1 --validation-episodes 5 --test-episodes 5
bash scripts/luoshi_python.sh scripts/luoshi_hil.py bc --config configs/local/ar5-insert.json --dataset runs/luoshi_hil/real-dataset-v1 --run-dir runs/luoshi_hil/real-bc-v1 --steps 20000
bash scripts/luoshi_python.sh scripts/luoshi_hil.py evaluate --config configs/local/ar5-insert.json --dataset runs/luoshi_hil/real-dataset-v1 --checkpoint runs/luoshi_hil/real-bc-v1/checkpoints/step_00020000 --output runs/luoshi_hil/real-bc-eval-v1 --episodes 5 --execute
```

导出只选择完整、成功、全人工的 `collect` 回合，按整回合划分 train/validation/test，拒绝跨任务/标定/backend 混合。失败/中止和 teleop/evaluation/online 回合保留原始记录，不混入初始 demo。评估默认从 policy 模式开始；在线 actor 默认先处于人工模式，回中后按 `p` 明确交还策略。

在两个终端启动实机 HIL（步数只是本次运行的目标，可按任务需要调整）：

```bash
# 终端 A：不打开机器人
bash scripts/luoshi_python.sh scripts/luoshi_hil.py learner --config configs/local/ar5-insert.json --dataset runs/luoshi_hil/real-dataset-v1 --run-dir runs/luoshi_hil/real-rl-v1 --steps 1000
```

```bash
# 终端 B：打开机器人，每回合 READY 等待人工开始
bash scripts/luoshi_python.sh scripts/luoshi_hil.py actor --config configs/local/ar5-insert.json --dataset runs/luoshi_hil/real-dataset-v1 --run-dir runs/luoshi_hil/real-rl-v1 --steps 2400 --execute
```

完成并审计后评估该 SAC snapshot：

```bash
bash scripts/luoshi_python.sh scripts/luoshi_hil.py evaluate --config configs/local/ar5-insert.json --dataset runs/luoshi_hil/real-dataset-v1 --checkpoint runs/luoshi_hil/real-rl-v1 --checkpoint-step 999 --output runs/luoshi_hil/real-sac-eval-v1 --episodes 5 --execute
```

实机续训与第 3 节相同：SAC 两个终端沿用原 run，分别提供大于已完成数的累计目标，actor 保留 `--execute`；BC 使用精确 snapshot 和新的目的 run。不要手工从 `buffer/` glob 全部 pickle 来恢复。

同一 run 的 actor 和 learner 分别持有进程生命周期锁，不能同时再启动第二个同角色进程。在线/人工纠正通道使用独立传输游标，恢复时从同一个已提交快照读取两类数据；actor 重启会补发已提交但未获确认的样本。若 learner 游标领先于 actor 持久化边界，按报错要求重启成对角色；若 learner 落后于保留的发送队列，重启 learner 从持久化数据恢复。不要手改游标；恢复保证以已确认的成对提交边界为准，不能挽回尚未落盘的回合。

## 7. 数据契约、持久化和后续仿真工作

动作是左臂 6 维接右臂 6 维的归一化 base 坐标 Cartesian 增量，顺序为平移 xyz、旋转向量 xyz，各值在 `[-1,1]`；`driver.action_scale` 分别给米/弧度每策略步的尺度。策略 20 Hz，当前配置 ServoJ 50 Hz。状态为 `(1,105)`：每侧 48 维（q7、dq7、TCP9、Cartesian reference9、夹爪实测比例1/有效性1、joint reference7、reference velocity7），再加左 TCP 到右 TCP 的相对位姿9。旋转采用前两列表示。joint reference 与 reference velocity 是控制器内部目标/滤波状态，纳入观测以免策略缺失执行状态；它们不冒充实测 q/dq。策略图像为三个语义键 `left_wrist`、`right_wrist`、`scene`。

回合日志包含实际执行动作、原策略建议、全局及每臂来源、takeover ID、control epoch、策略版本、两侧 SDK 派发时间、相机/关节/夹爪时间戳和标定契约。相机记录实际来源、重复帧及原始流元数据，不用处理完成时间掩盖采集年龄；超龄/未来样本/两臂或相机偏斜超限会拒绝 transition。SDK 回执表示两侧发送调用已返回，物理效果仍由后续反馈确认。

`buffer` 保存全部已执行在线 transition；`demo_buffer` 额外保存其中人工来源的相同 transition。人工接管锁存期间的保持帧也保持人工来源。纠正样本按独立 transition 保存真实 next observation，避免把互不连续接管段的图像拼接起来。两份 archive 先写入并同步，再以 `buffer_commits/*.json` 原子提交作为可恢复边界；恢复核对文件 hash、唯一 episode/step ID 和人工子集一致性，只读已提交批次，忽略未提交孤儿文件。原有 FR3 replay 恢复行为保留，这套成对提交规则用于新双臂实验。

回合外夹爪操作另写 `operator-events-*.json`，记录请求、ACK、完成/错误/中断状态与时间；开始回合时也把事件快照纳入 session。普通关闭时会保存最终事件状态，意外断电/强杀仍可能留下未完成请求，需要按现场反馈核对，不能当作已经完成。

旧 FR3 仿真数据/checkpoint 的 action、状态、相机、机器人和任务契约不同，新入口明确拒绝复用。要建立真正 AR-5 仿真，仍需左右精确 URDF/网格/惯量/关节限位、AG 夹爪机构/夹指、两基座和相机安装、物体和插座几何/接触参数，以及与本数据契约相同的控制执行状态。然后依次构建运动学/碰撞与接触验收、重新采集带 `sim` 来源的演示、重新预训练、独立 rollout 检验和 HIL 仿真接管数据；当前 synthetic 数据不能代替这些步骤，也不能作为实机成功率依据。周一实机数据链路可先走新实机 demo → BC 检验 → 人工接管/HIL，物理仿真重建须另行完成。

# 双臂控制迁移包

把整个 `dual_arm_rl` 文件夹复制到另一台电脑，无需保持原电脑目录结构。脚本通过自身位置加载 `sdk/`，可从终端或 PyCharm 启动。

## 文件入口

| 文件 | 用途 | 实机开关 |
| --- | --- | --- |
| `dual_arm_rl_servol.py` | 推荐 RL 入口：20 Hz action、独立进程 ServoL 发送、真实 state 回传 | `RUN_ROBOT` |
| `dual_arm_human_intervention.py` | 全人工 / RL 异常时鼠标接管；默认运行纯模拟验证场景 | `RUN_ROBOT`（默认 False） |
| `spacemouse_cartesian_rt.py` | 保留当前 SpaceMouse 笛卡尔回调方案，单臂遥操作 | `CONTROL_ROBOT` |
| `recover_joint.py` | 左右臂分别运动到指定关节角，用于 RL 起始构型 | `RUN_ROBOT` |
| `dual_arm_drag_sdk.py` | 双臂拖动示教 | `RUN_ROBOT` |
| `dual_arm_recover_sdk.py` | 双臂清错恢复，结束后下使能 | `RUN_ROBOT` |
| `check_environment.py` | 只检查解释器、SDK 导入与文件来源，不连接机器人 | 无 |
| `SDK与RL使用说明.md` | SDK 指令清单、状态机、ServoL 与回调对比、RL action/state 格式、参数说明 | — |
| `使用示例与人工接管.md` | 左右目标修改示例、模型/轨迹接入、state 读取、速度调整，以及人工接管的分步验证 | — |
| `tests/` | 机器人模拟对象的离线测试 | 无 |
| `reference/` | 原始 SDK 用法及历史说明，只供阅读；不是可直接运行的迁移入口 | — |
| `sdk/` | 本机 SDK 0.7.1.ar_6 的 Linux x86_64 / Python 3.11 库与类型提示 | — |
| `vendor/` | 本机正在使用的 PySpaceMouse 源码及许可证，保留 `AxisConvention.ROS` 支持 | — |

六个运行入口默认均关闭实机执行。原有五个入口默认直接提示后退出；人工接管入口默认运行模拟场景。更改对应开关后，运行脚本才会连接指定机器人；IP、目标和速度都在各脚本顶部修改。原目录下的历史脚本没有被改写。

## 目标电脑环境

- **Linux x86_64，CPython 3.11**；本迁移包只包含这个 ABI 的 SDK 动态库。建议使用与当前机器相近的 Ubuntu 系统。SDK 原始平台说明见 `sdk/SDK_README.md`。
- NumPy 1.26.4；SpaceMouse 可选依赖为 hidapi 0.15.0。
- Windows、ARM、Python 3.10/3.12 等环境需换用对应平台/版本的厂家 SDK，并调整导入路径；不能仅重命名 `.so`。本包没有声称跨这些平台通用。
- 目标电脑须能访问机器人网段。修改 `LOCAL_IP` 为那台电脑实际有线地址；脚本不会自动设置网络。
- RL ServoL 示例要求控制器具备已确认的 4.0 ServoL 能力。SDK 软件包版本与控制器固件版本是两回事。

## 迁移后先做离线检查

在目标文件夹内，以 Python 3.11 环境运行：

```bash
python -m pip install -r requirements.txt
python check_environment.py
python -m unittest discover -s tests -p 'test_*.py' -v
python dual_arm_rl_servol.py
```

最后一条默认只输出 `RUN_ROBOT=False`，不会连接。离线测试不代表实机网络、ServoL 时序或碰撞环境已验证。

接管验证：`python dual_arm_human_intervention.py`，默认模拟机器人与鼠标，约 7 秒结束并在 `logs/` 写记录。全人工/半人工的使用方法见 `使用示例与人工接管.md`。

若使用 SpaceMouse：

```bash
python -m pip install -r requirements-spacemouse.txt
```

脚本优先导入 `vendor/pyspacemouse`，无需安装一个可能 API 不同的 PySpaceMouse 版本。Linux USB 访问权限按 `vendor/PySpaceMouse_README.md` 配置；环境检查只导入库，不打开或枚举鼠标。

PyCharm 选择同一个 Python 3.11 解释器；运行文件选择本文件夹的脚本。无需把原电脑 SDK 目录加入 Sources Root，也无需为运行安装 `pybind11_stubgen`（`.pyi` 中的引用仅用于类型提示）。

## 开始实机验证时

先阅读 `SDK与RL使用说明.md`。修改 IP，退出其他控制会话，需要时单独恢复/初始化，再启用一个运行入口。

RL 第一次建议保留 `policy()` 的保持初始 TCP 行为，设置 `RUN_ROBOT=True`。运行 10 秒期间观察左右发送周期、`pair_ms`、`late_ms` 和状态更新。然后在 `policy()` 分别接入 `left_action`、`right_action`。要模拟模型输出抖动，可设置 `MODEL_JITTER_SECONDS=0.01`。

示例使用同一帧配对发送，不保证两台控制器硬件同步。发生 action/state 中断、SDK 错误或发送超期时请求停止双臂并清理；阻塞中的 SDK 调用必须先返回，Python 才能继续清理。

`recover_joint.py` 保留原版直接 SDK 风格及现有目标值，**没有异常/Ctrl+C 自动清理**；执行前须核对目标 rad。SpaceMouse 副本保留左臂 Rx=-90° 的本机方向修正，换机器人安装方式时需重新标定。

## 本包来源

SDK 动态库来自当前已使用的 `xcoresdk_python-v0.7.1.ar_6`；没有更改二进制。PySpaceMouse 来自当前工作区版本（本机安装元数据为 `2.1.1.dev11`），附原许可证。`MANIFEST.sha256` 用于检查复制前后文件一致性。

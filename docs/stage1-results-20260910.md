# 第 1～2 天阶段报告：SSH 服务器环境与接口基线

日期：2026-09-10（UTC）。对应 [执行计划](plan-0909-2.md) 的第 1～2 天。当前工作限定为环境部署、软件验证与接口梳理；第 3 天之后的 Mock、仿真和任务训练等待本阶段审查。

**结论：第 1～2 天的软件基线已完成，检查 9/9 通过，停在人工审查节点。** 这表示无硬件环境下的核心学习代码可用，不表示原始任务训练脚本可直接运行，或已具备插孔任务能力。

## 1. 进度

| 项目 | 状态 | 结果或证据 |
| --- | --- | --- |
| 读取仓库、计划与服务器环境 | 完成 | 基线提交 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a` |
| 独立 Python 3.10 环境 | 完成 | `/opt/conda/envs/hilserl`，Python 3.10.21 |
| JAX/CUDA 与训练依赖安装 | 完成 | JAX GPU JIT、`pip check` 和核心模块导入通过 |
| 原生 HID 库、编码器权重 | 完成 | 库安装成功；权重 SHA-256 与仓库一致 |
| 核心接口文档 | 完成 | [stage1-interfaces.md](stage1-interfaces.md) |
| GPU、buffer、模型更新及恢复检查 | 完成 | 9/9 项通过，详见下方原始结果 |
| 固化依赖与交付 | 完成，待你审查 | 139 个非 editable 运行依赖条目及两个本地包，配套报告与复跑说明 |

## 2. 服务器基线

- H20 可见；驱动 `535.161.08`，`nvidia-smi` 显示驱动 CUDA 能力 `12.2`；总显存 `97871 MiB`，开始时其他负载约 `9589 MiB`。该数字是当时快照，不是独占资源保证。
- 原有 `base` Python 3.12 和 `vtla` Python 3.11 环境均保留；本任务新建 `hilserl`。
- SSH 无显示器；不要求 X11、桌面或视频窗口。GPU 检查关闭 JAX 显存预分配，TensorFlow 在检查进程内仅使用 CPU。
- 未安装 ROS/机器人控制器、MuJoCo 或任务仿真。RealSense Python SDK 版本随最终依赖表记录；本阶段不连接相机和 SpaceMouse 设备。
- `hilserl` 环境约占磁盘 6.1 GB；安装后系统盘剩余约 62 GB。检查进程已退出，没有保留训练或服务进程。

### 已验证的主要版本

| 组件 | 版本 |
| --- | --- |
| Python | 3.10.21 |
| JAX / jaxlib | 0.4.35 / 0.4.34 |
| JAX CUDA plugin / PJRT | 均 0.4.35 |
| pip CUDA runtime / cuDNN | 12.6.68 / 9.3.0.75 |
| Flax / Optax / Chex | 0.8.5 / 0.2.3 / 0.1.87 |
| TensorFlow / TFP / tf-keras | 2.17.1 / 0.24.0 / 2.17.0 |
| Gymnasium / NumPy / SciPy | 0.29.1 / 1.26.4 / 1.11.4 |
| Orbax checkpoint | 0.6.4 |
| agentlace | 0.1.3，提交 `cf2c337c5e3694cdbfc14831b239bd657bc4894d` |
| RealSense Python SDK | 2.58.4.10922 |
| serl_launcher / serl_robot_infra | 0.1.2 / 0.0.1，editable 安装 |

驱动显示的 CUDA 12.2 与 Python 环境携带的 CUDA 库版本不是同一概念；本报告以实际 JAX 运算、卷积模型和反向传播通过为该组合的验证证据，不把 `nvidia-smi` 单独当成兼容性证明。

## 3. 安装中解决的问题

| 问题 | 处理 |
| --- | --- |
| 默认附加 NVIDIA pip 源持续 SSL 错误 | 对安装命令单独禁用该附加源，不改系统全局 pip 配置 |
| PyPI/GitHub 偶发 TLS 中断 | 包下载改用清华镜像；agentlace 独立克隆并固定提交，避免每次依赖解析都重新克隆 |
| JAX 与 jaxlib 版本不能机械设为相同 | 采用 JAX 0.4.35 CUDA extra 要求的 jaxlib 0.4.34 |
| 老 TensorFlow 与 JAX 的 ml-dtypes 约束冲突 | 使用 TF 2.17.1、TFP 0.24.0、tf-keras 2.17.0、ml-dtypes 0.4.1 |
| 仓库内 SpaceMouse 代码直接导入 easyhid | 补装 easyhid 与系统 HID 库 |
| 默认 Ubuntu 镜像返回 502 | 下载 Ubuntu 官方包；SHA-256 与本机 apt 索引一致后安装 |
| editable 安装成功但无法导入 `franka_env` | 仓库缺少包根目录 `__init__.py`，补齐后重新安装；不依赖临时 PYTHONPATH 绕过 |

新增系统包：`libusb-1.0-0=2:1.0.23-2build1`、`libhidapi-hidraw0=0.9.0+dfsg-1`、`libhidapi-libusb0=0.9.0+dfsg-1`。未升级系统驱动或其他既有包。

预训练编码器使用仓库已有文件，缓存至 `~/.serl/resnet10_params.pkl`，SHA-256：`175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b`。

## 4. 审查材料

- [环境说明](../environment/README.md)：激活、复跑检查、重建方法。
- [依赖约束](../environment/constraints-server.txt)：兼容版本选择。
- [完整依赖锁定](../environment/requirements-server.lock.txt)：所有运行依赖及两个本地 editable 包。
- [接口文档](stage1-interfaces.md)：观测、动作、坐标系、数据、通信和 checkpoint。
- [检查脚本](../scripts/verify_stage1.py)：真实调用仓库 BC/SAC/分类器和 buffer，以合成张量验证运行依赖。
- [机器可读结果](reports/stage1-20260910.json)、[完整检查日志](reports/stage1-20260910.log)：保留具体版本、耗时、指标和告警。

### 实际检查结果

最终成功运行窗口：`2026-09-10 01:22:18～01:23:20 UTC`。双路 `(1,128,128,3)` 图像、19 维 state、6 维动作；模型检查 batch size 为 2，非性能基准。checkpoint 检查从更新前状态恢复，验证读回的确实是更新后的磁盘状态。

| 检查 | 结果 | 证据 |
| --- | --- | --- |
| 源码语法 | 通过 | 86 个 Python 文件 AST 解析，无新增 pyc |
| 依赖一致性 | 通过 | `pip check`: `No broken requirements found.` |
| 核心模块导入 | 通过 | 16 个核心/SDK 模块，包括 BC/SAC、hybrid agent、replay、wrapper、agentlace |
| GPU/JIT | 通过 | `cuda:0`；矩阵乘法数值断言通过 |
| replay 与合成输入契约 | 通过 | 16 条 transition、17 个槽位；前后图像关系及 packed shape 校验通过 |
| 编码器权重 | 通过 | 已缓存，SHA-256 一致 |
| BC | 通过 | 前向、1 次更新、参数实际改变；checkpoint 全部 state 叶节点恢复一致 |
| SAC | 通过 | 动作有界、1 次更新、参数实际改变；checkpoint 恢复一致 |
| 奖励分类器 | 通过 | 二分类前向/梯度更新；loss 约 0.7135，step 增至 1 |

BC 示例默认没有 tanh 输出约束，检查中出现大于 1 的原始动作是其配置行为；`FrankaEnv.step` 会裁剪。新环境必须保留实际执行动作与裁剪边界，不能把 BC 输出原样发送给硬件。

日志仍含 TensorFlow CUDA factory 重复注册、旧 Gym 提示以及 Orbax 弃用警告；本次没有导致检查失败，不等于后续升级可以忽略版本兼容。

交付复核：锁定文件 139 个非 editable 条目中的固定版本与安装值一致；`agentlace` 的 20 个 Python 源文件与固定提交检出内容逐文件一致；10 个本地文档链接有效。现有源文件未做任务逻辑重构。

### 审查时复跑

在仓库根目录执行（约一分钟，首次编译耗时可能不同）：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate hilserl
PYTHONDONTWRITEBYTECODE=1 python scripts/verify_stage1.py \
  --require-gpu --report /tmp/hilserl-stage1-review.json
```

脚本自行配置无界面绘图、关闭 JAX 大块预分配和 W&B 上传，不会连接真实机器人，也不会写入训练数据目录。返回码 0 表示通过；非零时查看 JSON 中的失败项。GPU 须处于可用状态。

## 5. 本阶段与后续任务的分界

代码中的旋转动作使用 `Rotation.from_rotvec`，不能将计划里的 `delta_rpy` 当成 Euler 角增量。基础环境使用 RGB 图像；RGB-D 深度尚未接入策略。BC checkpoint 也不能直接当 SAC checkpoint 加载。这些基线结论已写入接口文档。

现有 `fake_env` 仍访问真实 `/getstate`、RAM 配置顶层导入 `pynput`、部分循环忽略 `truncated`、BC 空数据判断错误等问题留待第 3～5 天改造。本次不把合成张量验证描述为 actor/learner rollout、仿真收敛或真实插孔成功。

另行实测了纯 SSH 的 `experiments.mappings` 导入，确认报 `failed to acquire X connection: Bad display name`；`rospy` 和 `mujoco` 均未安装。因此当前验收入口是 `verify_stage1.py`，**不能直接运行原始 `run_actor.sh`/`run_learner.sh` 就开始训练**。本阶段唯一生产包代码改动是补齐 `franka_env/__init__.py`；安装生成的旧 egg-info 元数据变化已清理，原计划和已有文件改动均保留。

审查后下一阶段优先事项：独立 spec/mock 环境、硬件输入延迟初始化、数据和终止语义测试、actor/learner 双进程通信与失联处理。进入真机前仍需提供机器人型号、控制接口和现场设备配置。

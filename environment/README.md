# SSH 服务器环境

本目录对应第 1～2 天的软件基线，目标为 Linux x86_64、Python 3.10、NVIDIA H20。无需显示器或仿真环境。GPU 验证使用合成张量，不连接机器人。

## 已有服务器使用

在仓库根目录运行：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate hilserl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1
python scripts/verify_stage1.py --require-gpu --report /tmp/hilserl-stage1-review.json
```

不需要 `DISPLAY`、`ssh -X` 或 `xvfb`。检查脚本让 TensorFlow 使用 CPU，把 GPU 留给 JAX；关闭 JAX 默认大块显存预分配。不要把 `PYNPUT_BACKEND=dummy` 设置成全局变量，它不能替代真实遥操作。

## 重建依赖

`constraints-server.txt` 给出兼容版本约束；`requirements-server.lock.txt` 记录验收时的完整 Python 包版本。先建立独立环境，再从仓库根目录安装：

```bash
conda create -n hilserl python=3.10 pip -y
conda activate hilserl
PIP_CONFIG_FILE=/dev/null PIP_EXTRA_INDEX_URL= \
PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
python -m pip install -r environment/requirements-server.lock.txt
python -m pip check
```

`agentlace` 使用仓库要求的 Git 提交 `cf2c337c5e3694cdbfc14831b239bd657bc4894d`。安装仍需要访问包源和 GitHub；锁定文件保证版本选择，不保证外部源持续可用。原始 requirements 多为最低版本约束，直接重装会改变依赖组合。

本次补齐了仓库缺失的 `serl_robot_infra/franka_env/__init__.py`。重建时需包含该文件，否则 `find_packages()` 会漏掉 `franka_env`，导致 pip 安装成功但模块导入失败。

初次解析约束时的安装命令为：

```bash
python -m pip install -c environment/constraints-server.txt \
  'jax[cuda12]==0.4.35' -r serl_launcher/requirements.txt \
  -e ./serl_launcher -e ./serl_robot_infra easyhid
```

注意 JAX 0.4.35 的 CUDA extra 要求 `jaxlib==0.4.34`，两者小版本不同是该发布包的依赖要求。TensorFlow 2.17.1、TFP 0.24.0、tf-keras 2.17.0 与 `ml-dtypes==0.4.1` 配套，避免 TensorFlow 2.15 与此 JAX 的依赖冲突。

## 系统库与权重

Ubuntu 20.04 需要 `libhidapi-hidraw0`、`libhidapi-libusb0`、`libusb-1.0-0`，用于仓库 SpaceMouse 模块导入。常规安装命令为 `apt-get install -y libhidapi-hidraw0 libhidapi-libusb0`。这些是系统包，不由 pip 锁定；本次实际版本见阶段报告。服务器已有 OpenGL/EGL 动态库，本阶段不调用图像显示窗口。

仓库自带的 `examples/experiments/resnet10_params.pkl` 已缓存到 `~/.serl/resnet10_params.pkl`。重建时可以使用：

```bash
test -f ~/.serl/resnet10_params.pkl || \
  install -D -m 644 examples/experiments/resnet10_params.pkl ~/.serl/resnet10_params.pkl
sha256sum examples/experiments/resnet10_params.pkl ~/.serl/resnet10_params.pkl
```

已验证权重 SHA-256：`175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b`。

## 第 1～2 天的历史边界

没有安装 ROS、机器人控制器或 MuJoCo 插孔环境，也没有启动硬件采集和 actor rollout。`pyrealsense2`/`rospkg` 安装成功只表示 Python SDK 可用；不表示相机、ROS 或机器人已连接。

现有示例配置会导入 `pynput`，在纯 SSH 环境下可能失败；`fake_env=True` 还会访问机器人 HTTP 接口。当前以独立软件检查脚本验收，后续按照 [接口清单](../docs/stage1-interfaces.md) 实现无硬件的配置、Mock 和仿真路径。

## 第 3～5 天更新

已新增 `nubelax_mock` 实验、无网络的环境规格路径，以及 Mock HTTP / Actor / Learner 联调入口。RAM/USB 的规格构造已避开机器人请求和奖励模型加载，RAM 的键盘依赖改为真实环境初始化时导入。没有将全部真机实验改造为无硬件任务。

运行方式、接口和恢复边界见 [Mock 开发指南](../docs/stage2-mock-guide.md)，验收记录见 [第二阶段报告](../docs/stage2-results-20260910.md)。继续使用原 `hilserl` 环境与锁定版本，无需新建环境或安装仿真器。

## 第 6～9 天更新

已安装 MuJoCo 3.3.5 及 EGL 渲染依赖，新增版本锁定在 [requirements-sim.txt](requirements-sim.txt)，原第二阶段依赖锁定保留。运行 `python -m pip install -r environment/requirements-sim.txt` 补齐这三个包；源码包含新增模型资源。

验证使用 `MUJOCO_GL=egl`、`PYOPENGL_PLATFORM=egl`，实际后端为 NVIDIA H20。服务器长时间 rollout 若在 EGL 像素回读处 abort，安装软件渲染后端并切换环境变量：

```bash
apt-get install -y libosmesa6
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

OSMesa 只负责 MuJoCo 图像渲染，JAX 训练仍使用 GPU。详细命令见 [仿真指南](../docs/stage3-simulation-guide.md)，根因和可执行的 Z guard 方案见 [D3 根因复核报告](../docs/stage3-root-cause-and-sim-plan.md)，结果及 BC 闭环性能限制见 [第三阶段报告](../docs/stage3-results-20260910.md)。

使用 D3.8 checkpoint 从正式 NubelaX 配置入口评估时，显式加载同一份 state 统计并启用 Z guard：

```bash
export NUBELAX_STATE_STATS="$PWD/docs/reports/stage3/runs/diagnosis-d38-20260911T073918Z/state-stats.json"
export NUBELAX_Z_GUARD=1
```

两个变量只作用于非 `fake_env` 的评估环境；离线训练和示范采集不会自动修改 state 或 action 标签。

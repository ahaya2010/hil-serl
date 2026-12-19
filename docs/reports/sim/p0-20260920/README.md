# P0 本机与 FR3 基线执行记录

执行日期：2026-09-20。当前状态：**P0 本机软件验收通过，FR3 配置清单已建立；真机现场项待 P8。**

范围：Python 3.10、Blackwell JAX、Stage 1/2 回归、连续视觉 SAC 更新、
分布与 checkpoint 检查、FR3 配置登记。未连接机器人、未启用控制器，
MuJoCo 任务、渲染和接触属于后续 P1/P2。

## 验收结果

| 项目 | 实测结果 |
| --- | --- |
| Python / 依赖 | Python 3.10.21；`pip check` 无冲突 |
| GPU | NVIDIA RTX PRO 5000 Blackwell；强制 `JAX_PLATFORMS=cuda` |
| Stage 2 协议 | 19/19，通过 |
| Stage 1 | 10/10，通过；含 BC、SAC、分类器参数更新与恢复 |
| 连续视觉 SAC | 100 次，参数/指标有限；含构建及恢复检查共约 55.7 s |
| 有界分布 | 128 个样本；范围、解析 log-prob、解析梯度、近边界有限值通过 |
| Mock 联调 | 1000 个 transition；10 个 learner 外层更新；5 次参数接收 |
| 接管分流 | 100 个 scripted correction；200 次图像对应抽样通过 |
| 终止和保存 | 25 次时间边界；1000 条 transition 保存和审计一致 |
| 独立进程恢复 | optimizer step 20 恢复，继续更新到 21，参数实际变化 |
| 产物审计 | 通过，保存源文件及产物 SHA-256 |

小报告：[GPU 基线](baseline.json)、[联调](integration.json)、
[协议测试日志](unit.log)、[产物审计](audit.json)、[包来源](package-sources.json)。
完整日志和失败尝试保存在 `runs/p0/reviews/`；通过的实际数据和 checkpoint 位于
`runs/p0/artifacts/hilserl-stage2-040jpaq2/`，未提交到源码。
上述 synthetic tensor / Mock 结果不代表物理仿真、人工接管或任务收敛。

## 复现

```bash
# 新机器：先安装 Miniforge，再按精确 Conda 清单创建独立环境。
conda create -n hilserl --file environment/conda-local-linux-64.explicit.txt
conda activate hilserl
python -m pip install -r environment/requirements-local.lock.txt
# 按 environment/README-local.md 准备本地 ResNet 权重后：
HILSERL_PYTHON="$(command -v python)" bash scripts/reproduce_local_p0.sh
```

无 `.pre-commit-config.yaml`，因此未运行未配置的全仓库格式化；Python 编译、
Shell 语法及 `git diff --check` 通过。已恢复安装/编译改动的历史跟踪元数据和 pyc，
保留用户原有 `docs/stage3-preflight-20260910.md` 修改。

## 实施

- 新建 `$HOME/miniforge3/envs/hilserl`，Python 3.10.21；Miniforge 安装器经官方 SHA-256 校验。
- 新增独立本机 requirements / candidate constraints，保留旧 server 基线。
- 全仓库旧 `jax.tree_map/tree_leaves` 切换到 `jax.tree_util`。
- 有界动作 affine 变换改用 `Block(ScalarAffine)`，避免旧自动求逆路径。
- 四个训练入口共用 TensorFlow CPU 初始化，JAX 使用 GPU。
- Stage 1 补充连续 SAC 更新、有界分布解析值/梯度检查及分类器参数/优化器恢复。
- 新增 `scripts/reproduce_local_p0.sh`；生成数据、日志和 checkpoint 存放于 `runs/p0/`。
- 新增 FR3 硬件清单，分别标记用户确认范围、待现场测量与仿真候选；真实参数未冻结。

## 环境来源

[Miniforge 26.7.2-0](https://github.com/conda-forge/miniforge/releases/tag/26.7.2-0)
安装器 SHA-256：`281b0ac7d550802efc81af633225a5e6116d29ae72f3ab4eae7168c3931a4c05`。

预训练 ResNet10 SHA-256：
`175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b`。
仓库原文件和本机 `$HOME/.serl/` 副本一致。

安装、解析和安装器记录位于 `runs/p0/bootstrap/`。

## FR3 现场待办

按 [FCI 软件兼容说明](https://frankarobotics.github.io/docs/compatibility.html)
和 [FR3 兼容矩阵](https://franka.de/fr3-compatibility-matrix)，先获取实物
Arm/Control 修订、System Image、FCI 状态及控制机情况，再选择一条控制路线。
现有 `franka_server.py` 使用 ROS 1；训练工作站 Ubuntu 24.04 的依赖安装不能
作为 FR3 控制端验收。`libfranka`、驱动和控制器版本均保持待确认。

还需现场登记工具质量/质心与 TCP、工件和孔座 CAD/间隙、相机参数、
控制周期/限幅/力参考点，以及停止和恢复机制。模板位于
`configs/fr3_preheld/hardware_manifest.example.json`，实际部署配置使用
忽略目录 `configs/local/`。所有真机动作验收留到 P8。

## 首轮候选修正

首次 `pip check` 和 19 项协议测试通过，但 GPU 导入失败：解析器选择了
`nvidia-cusparse-cu12==12.5.10.65`，它引用
`__nvJitLinkGetErrorLogSize_12_9`，而原候选限制 nvJitLink 为 12.8。
动态加载直接复现了未定义符号。将 nvJitLink 约束调整为 `>=12.9,<13`，
实际安装 12.9.86 后，JAX CUDA 加载、分布运算和视觉 BC 更新/恢复通过。
CUDA runtime/NVCC/NVRTC 仍为 12.8 系列；未忽略版本检查或使用 `--no-deps`。
失败记录保留于 `runs/p0/reviews/recheck-20260920T093300Z-PXgQ/`；
修正安装的来源位于 `runs/p0/bootstrap/nvjitlink-install.json`。

首次联调完成了 1000 步采样和 learner checkpoint 保存，但新版 Orbax 无法用
`target=None` 恢复含 PositionalSharding 的 JAX 数组。验证脚本改为根据
`nubelax_mock.TrainConfig` 构建真实 SAC 状态模板，再恢复全部模型/优化器状态；
额外在独立验证进程恢复后执行一次更新，检查 step 递增、有限指标和参数变化。
首轮失败记录保留在 `recheck-20260920T093409Z-MAaf/integration.json`。

# 第 6～9 天阶段报告：无头仿真与离线训练

日期：2026-09-10 UTC。前置提交 `2554c1a` 已成功推送到 `git@github.com:ahaya2010/hil-serl.git`，第二阶段干净复现记录见 [clean-20260910T040502Z](reports/stage2/clean-20260910T040502Z/README.md)。现有 `origin` 保留，新增远端名为 `ahaya2010`，main 跟踪该开发远端。

**工程流程验收通过，BC 闭环策略尚不可用。** 本阶段完成 MuJoCo/EGL、360 段轨迹采集、BC 1000 次更新、奖励分类器 500 次更新、checkpoint 恢复和归档。BC 在 20 个独立 seed 上成功数为 0；不得将规则示范的成功率当成学习策略的成功率。本阶段完成后停在审查节点。

## 1. 实现与环境

| 项目 | 落地内容 |
| --- | --- |
| 物理环境 | `serl_robot_infra/nubelax/sim_env.py`，真实 MuJoCo 接触求解，mocap/weld 驱动刚体 peg；无真机调用 |
| 模型资源 | `nubelax/assets/peg_in_hole.xml`，圆柱 peg + 16 个凸 box 组成近似圆孔；模型 XML 随本地包安装 |
| 实验配置 | `examples/experiments/nubelax_sim/`，延迟导入仿真模块；保留现有 mock 和真机配置 |
| 训练与回放 | `scripts/stage3_pipeline.py` 复用仓库 BC、ResNet10、replay 和分类器；`replay_stage3_episode.py` 重新执行归档轨迹 |
| 一键验证 | `scripts/verify_stage3.py`，分进程采集/训练，保存阶段 wall-clock 和产物 SHA-256 |
| 依赖 | Python 3.10.21、MuJoCo 3.3.5、GLFW 2.10.2、PyOpenGL 3.1.10；原 JAX/Flax 版本保持一致，`pip check` 通过 |
| 无头渲染 | EGL，GL vendor 为 NVIDIA，renderer 为 H20，OpenGL 4.6.0 / 驱动 535.161.08；非软件渲染 |

运行命令与契约见 [仿真指南](stage3-simulation-guide.md)，实际版本见 [runtime.json](reports/stage3/review-lclebayy/runtime.json)。已检查初始/插入图像与 MP4，可见两个不同视角、非空场景和真实状态变化，不需要 DISPLAY。

## 2. 实测验收

完整运行窗口 `05:29:24～05:35:28 UTC`，总 wall-clock 363.72 s。此数包含采集、首次编译、训练、恢复、BC 闭环评估及文件校验，不作为训练吞吐基准。

| 检查 | 实测结果 |
| --- | --- |
| MuJoCo/EGL 测试 | 7/7 通过；双视角、seed 一致、延迟 0/1/2、成功插入、碰壁过力、限位、非法动作、暂停关闭 |
| 第二阶段回归 | 19/19 通过，18.384 s；[日志](reports/stage3/review-lclebayy/stage2-regression.log) |
| 采集 | 360 个 episode、28,488 条 transition；303 成功、57 失败；60 个 episode 检测到接触力 |
| 规则控制器 | 300 段对准/下降示范全部成功；另 60 段直接下降，其中 3 段偶然成功，按实际结果标注 |
| 随机化 | 每 episode 保存 XY/yaw/roll/pitch 初态、摩擦、间隙和 0～2 步延迟，所有 seed 和划分可查 |
| 物理回放 | seed 0、1、4，共 288 条动作；state 最大误差 0，图像逐帧完全一致，包含失败和两步延迟；[replay.json](reports/stage3/review-lclebayy/replay.json) |
| BC 数据 | 240 个训练 episode、15,279 条训练 transition；60 个独立验证 episode |
| BC 更新 | 实际 1000 次；验证动作 MSE 从 7.006402 降至 0.182937（六维平方误差求和的样本均值） |
| BC 闭环 | seed 10000～10019，成功 **0/20**，全部达到时间上限；最高接触合力约 29.75 N |
| BC checkpoint | 保存 500、1000 步 checkpoint，最终模型单独归档；恢复实际 state.step=1000，全部 state 叶节点一致 |
| 分类器数据 | 训练 242 正/6336 负，验证 61 正/1584 负；先按 episode 划分，再采样 |
| 分类器更新/恢复 | 500 次更新；实际 checkpoint 读回 state.step=500，全 state 一致 |
| 分类器验证 | 固定阈值 0.5：precision 95.24%、recall 98.36%；TP=60、FP=3、FN=1、TN=1581 |

阶段进程耗时分别为：测试 3.27 s、采集 254.66 s、BC 72.98 s、分类器 31.21 s；BC 阶段包含数据读取、训练、checkpoint 校验和 20 次闭环评估。原始命令与 UTC 起止见 [wall-clock.jsonl](reports/stage3/review-lclebayy/wall-clock.jsonl)。

## 3. 审查材料与归档

主报告：[result.json](reports/stage3/review-lclebayy/result.json)。该文件包含当次运行的 110 个源码/配置 SHA-256；后来独立执行的回放脚本 SHA 记录在 replay.json。运行时 Git HEAD 为已推送的前置版本，阶段三源码当时位于工作区；交付提交会与上述实际执行源码逐一核对。

产物约 **521 MB、788 个文件**，位于 `docs/reports/stage3/runs/review-lclebayy/`，由 Git 忽略；小体积源码、报告、日志和校验清单纳入 Git。跨账户全量读取检查见 [readability.log](reports/stage3/review-lclebayy/readability.log)。

```text
docs/reports/stage3/review-lclebayy/
  result.json / runtime.json / replay.json
  wall-clock.jsonl / unit.log / collect.log / bc.log / classifier.log
  stage2-regression.log / files.sha256 / readability.log
docs/reports/stage3/runs/review-lclebayy/
  model.xml / dataset.json / collection.json
  episodes/episode_<index>.npz + .jsonl
  previews/episode_<index>_initial.png + _final.png + .mp4
  previews/classifier_error_<index>_label_<label>.png
  bc.json / bc-wall-clock.jsonl / bc-checkpoints/ / bc-final/
  classifier.json / classifier-validation.json
  classifier-wall-clock.jsonl / classifier-checkpoints/
```

在仓库根目录复核：

```bash
sha256sum -c docs/reports/stage3/review-lclebayy/files.sha256
python scripts/replay_stage3_episode.py \
  --run-dir docs/reports/stage3/runs/review-lclebayy --report /tmp/stage3-replay-review.json
python scripts/verify_stage3.py
```

首次完整验收未使用 resume。逐阶段训练日志保留更新次数、单调时间、UTC 和恢复事件。验证完成后训练及渲染进程均退出。

## 4. 未达到的能力与后续工作

BC 的离线误差下降没有转化为闭环插入成功。已知数据使用延迟后的实际执行动作作训练标签，观测仅包含单帧 state/图像、未显式提供延迟队列；这可能造成监督目标与当前决策状态的对应问题。亚毫米对准误差积累、原始 proprio 的尺度和训练覆盖量也需检查。这些是待验证的解释，尚未建立因果结论。

下一步优先保存失败 rollout 的逐步诊断，检查 proposal/执行动作的时间对应；比较包含控制延迟状态或历史观测的方案，并检验 proprio 归一化与训练步数。保留本次 1000 步基线，不通过更换评估 seed 或放宽成功阈值改变本次 0/20 结论。改进后使用新的、预先固定的独立测试种子报告结果。

分类器验证只覆盖同一仿真模型下的独立 episode，存在 3 个误报和 1 个漏报；不能据此替代硬成功判据、力限位或真机验证。圆孔为 16 段多边形近似，场景固定、无深度、无柔性线束、无传感器噪声，也没有机械臂关节/执行器模型。

第 10～12 天的标注浏览工具、长时 Actor/Learner 验证和现场安装清单尚未执行。进入真实在线 RL 前，仍需解决 BC 闭环失败并完成真实控制、相机和安全验收。本阶段交付支持后续软件开发，不代表插接 Demo 已可展示。

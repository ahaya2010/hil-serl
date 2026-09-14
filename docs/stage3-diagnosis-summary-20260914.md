# Stage 3 诊断与修复摘要

日期：2026-09-14。目标是在当前服务器的 MuJoCo 无头环境中解释 BC 的 `0/20`，并得到可复现的仿真闭环结果。

## 结论

原始 `0/20` 最有证据支持的主要瓶颈是 **state 输入没有按训练集统计量归一化**。19 维 state 中，XY 位姿标准差约为 `0.002 m`，而 `tz/rz` 的尺度约大一个数量级；经过第一层 Dense 后，毫米级横向误差的信号被压弱，策略在训练集上也无法正确拟合趋近段的 XY 动作。D3.6 的单变量结果直接证实了这个输入表示问题，但归一化在 1000 步时仍为 `0/20`，所以它不是唯一需要处理的因素。

归一化打开了 XY 的有效信号通路：`dA_x/dstate_x` 从 `0.191` 提升到 `54.03`，`dA_y/dstate_y` 从 `0.238` 提升到 `50.39`，验证集 XY RMSE 分别下降 `24.7%` 和 `44.6%`。但只训练 1000 步仍为 `0/20`，训练延长到 10000 步为 `6/20`，D3.8 的 30000 步 checkpoint 达到 `18/20`。

该 checkpoint 的剩余失败最符合 **XY 输入对 Z 输出的串扰**：敏感性分析显示 XY 输入会明显影响 Z 输出，失败视频中出现正 Z 动作把 TCP 抬到插孔上方，随后 rollout 超时或下降深度不足。将正 Z 截为零后同一 checkpoint 达到 20/20，这是对该失败机制的干预支持。动作标签的 `commanded/executed` 差异和 action delay 已做初步单变量检查，但目前不能宣称已经排除；它们仍需在真机阶段按实际队列和安全层语义核对。

## 主要改动

1. 新增 [NubelaX wrappers](../serl_robot_infra/nubelax/wrappers.py)：
   - `NubelaXStateNormalizer` 使用 D3.8 训练集的 19 维 mean/std 做 state z-score；恒零维度使用 `std=1`。
   - `NubelaXZGuardWrapper` 位于策略输出和 action queue 之间，仅将正的 `a_z` 截为 `0`，其它动作轴保持不变，并记录 raw/guarded action。
2. 更新 [仿真配置](../examples/experiments/nubelax_sim/config.py)：通过 `NUBELAX_STATE_STATS` 和 `NUBELAX_Z_GUARD=1` 显式启用上述适配层；`fake_env` 不启用它们，数据标签和物理环境本身不被修改。训练或评估进程若设置这些变量，所有非 `fake_env` 环境都会应用对应包装器，因此应在评估入口显式设置并记录。
3. 新增 [Z guard 评估脚本](../scripts/stage3_z_guard_eval.py) 和 [过程视频录制脚本](../scripts/record_stage3_z_guard_videos.py)，保存逐步 state/action、终止原因、视频、运行摘要和 SHA-256 清单。
4. 服务器 EGL 长时间像素回读会 abort，补充 OSMesa 配置；OSMesa 负责渲染，JAX 设备按运行环境配置，训练阶段已验证使用 GPU。

## 验证结果

使用固定的 D3.8 `step-30000` 权重、state 统计量和 `argmax=True`：

| 数据集 | raw BC | BC + Z guard |
| --- | ---: | ---: |
| 开发 seed `10000-10019`，重复 3 次 | `18/20`、每次一致 | `20/20`、每次一致 |
| 独立 holdout `20000-20019` | `17/20` | `20/20` |

guard 只修改了正 Z 命令；未改 checkpoint、物理参数、seed 或 action queue。视频和逐步轨迹见 [视频归档](reports/stage3/runs/z-guard-videos-20260914/)；建议先看 [对比总览](reports/stage3/runs/z-guard-videos-20260914/videos/comparison-overview.mp4)。所有视频均通过解码、尺寸、帧数和 `files.sha256` 校验。该 guard 是当前插入仿真的策略适配层，不能直接视为真机安全限位实现。

## 当前边界与下一步

这证明了仿真中的可执行闭环方案，但不代表策略已经学会力反馈：当前所有成功 rollout 的峰值力均为 `0 N`，与本轮示范中 force/torque 维度恒为零的观测一致，尚未通过独立消融证明因果关系。后续应保留无 guard 的原始结果作为回归基线，单变量训练一个内生 Z 约束策略，并在新的独立 seed 上验证；进入真机前还要重新检查 commanded/executed 标签、action queue 和安全限速语义。

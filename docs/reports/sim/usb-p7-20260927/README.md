# USB A/B P7a：无接管独立插入评估

每种策略使用相同的 100 个新 reset seed（A/B 各 50）。默认双相机、220 步上限；成功由物理几何和持续时间判定。

| 策略 | 成功数 | A / B | 成功率 95% Wilson 区间 | 峰值工具接触力 N | 失败原因 |
| --- | --- | --- | --- | --- | --- |
| random | 0/100 | 0/50, 0/50 | 0.0%–3.7% | 23.24 | time_limit: 92, force_limit: 4, arm_collision: 3, invalid_geometry: 1 |
| expert | 100/100 | 50/50, 50/50 | 96.3%–100.0% | 0.00 | 无 |
| bc_shared | 7/100 | 6/50, 1/50 | 3.4%–13.7% | 13.97 | force_limit: 37, time_limit: 56 |
| sac_none | 0/100 | 0/50, 0/50 | 0.0%–3.7% | 0.00 | time_limit: 100 |
| sac_scripted | 0/100 | 0/50, 0/50 | 0.0%–3.7% | 0.00 | time_limit: 100 |
| sac_human | 0/100 | 0/50, 0/50 | 0.0%–3.7% | 0.00 | time_limit: 50, arm_collision: 50 |
| bc_dual_reference | 88/100 | 41/50, 47/50 | 80.2%–93.0% | 0.52 | time_limit: 12 |

训练预算和来源：

| 策略 | 环境步 | optimizer 更新 | scripted / human 纠正步 | 训练 wall 秒 |
| --- | --- | --- | --- | --- |
| bc_shared | 离线，18,977 个示范 transition | 10000 | 0 / 0 | 50.3 |
| sac_none | 10000 | 2000 | 0 / 0 | 599.1 |
| sac_scripted | 10000 | 2000 | 2874 / 0 | 612.1 |
| sac_human | 12391 | 2476 | 2874 / 1948 | 2897.4 |

本轮是单训练 seed 的 L1 工程评估。区间反映测试场景采样，不覆盖不同训练 seed 的差异。

BC wall 为训练循环耗时；SAC 为累计各会话进程耗时，包含启动、暂停及人的操作等待。初始示范均为 18,977 个 transition；实际纠正来源在绑定文件中逐会话记录。

expert 使用真实孔座几何，是特权专家基线；所有模型评估均无人工或脚本接管。SAC none/scripted 的交互与更新预算一致。

bc_dual_reference 是原有分孔模型，编码器与归一化不同；sac_human 经历额外更新及偏置练习场景，两者只作描述性参考。

P7b 三种子长训练、L2/相机/光照/夹持偏置迁移诊断、state-only 重训对照尚未完成。本轮不能证明真机能力或完整 A/B 搬运、拔出和 20 次连续循环。

原始记录：protocol.json、bindings.json、每策略 report.json / 每回合 JSONL / 首个 A 与 B 双相机视频。

## 判定与核验

按用户要求止于 P7a 的 L1 单种子评估，不启动 P7b。共享 BC 与三种 SAC 均未达到 80% 自主插入目标；旧分孔 BC 参考为 88%，A/B 为 82%/94%。旧模型根据已知目标选择 A/B 网络，不能将其解释为共享策略已学会自主识别和选择母口。

全部 700 回合、116,014 步完成且无评估异常、无接管；配对 seed 的随机场景参数和机器人初始状态完全相同。审计逐回合核对输入/动作、终止原因、模型哈希及 14 段 A/B 视频帧数，见 [audit.json](audit.json)。

**渲染一致性备注：** 100 个配对 seed 中有 12 个的 wrist_1 初始图像哈希不完全相同；wrist_2 全部一致。事后重新采样复现了其中 9 个 seed 的两种原始哈希，对应 1–2 个像素、最大 1 灰度级差异，关节位置逐值一致。600000017、600000067、600000073 三个 seed 未完整复现两种原始哈希，因此不能声称全部图像逐字节一致或全部差异已经量化；也没有另外测量这种差异对模型动作或成功率的影响。原测试样本、模型、轨迹和统计未修改，审计状态为 `passed_with_rendering_note`，详见 [渲染诊断](render-variants.json)。

5 项 P7 回归测试通过；受影响脚本及两个 Python 包完成 compile 检查；实际完成 7 组各 100 回合测试。训练检查点通过完整恢复核验，BC 最优模型只按离线 validation 选择。

峰值力统计仅覆盖工具接触，不能代替连杆碰撞力；人工训练后 SAC 的 A 全部超时，B 全部因连杆碰撞停止。10 N 为工具接触停止阈值，单个物理子步的实测值可能高于它。

本轮为默认相机及默认小扰动范围下的独立局部插入；P7b、多条件迁移诊断、完整连续 20 轮插拔及真实机器人测试均未在此轮完成。

![P7a 成功率和 95% 区间](success-rates.png)

## 默认双相机录像

每个视频左侧为 wrist_1，右侧为 wrist_2；都是实际输入图像。所有模型测试无人工或脚本接管；expert 单列为使用几何真值的脚本基线。视频对应每组第一个 A/B 测试回合，不按是否成功挑选。

| 策略 | A | B |
| --- | --- | --- |
| random | [time_limit](../../../../runs/p7-usb-20260927/L1/random/600000000.mp4) | [time_limit](../../../../runs/p7-usb-20260927/L1/random/600000001.mp4) |
| expert | [success](../../../../runs/p7-usb-20260927/L1/expert/600000000.mp4) | [success](../../../../runs/p7-usb-20260927/L1/expert/600000001.mp4) |
| bc_shared | [force_limit](../../../../runs/p7-usb-20260927/L1/bc_shared/600000000.mp4) | [time_limit](../../../../runs/p7-usb-20260927/L1/bc_shared/600000001.mp4) |
| sac_none | [time_limit](../../../../runs/p7-usb-20260927/L1/sac_none/600000000.mp4) | [time_limit](../../../../runs/p7-usb-20260927/L1/sac_none/600000001.mp4) |
| sac_scripted | [time_limit](../../../../runs/p7-usb-20260927/L1/sac_scripted/600000000.mp4) | [time_limit](../../../../runs/p7-usb-20260927/L1/sac_scripted/600000001.mp4) |
| sac_human | [time_limit](../../../../runs/p7-usb-20260927/L1/sac_human/600000000.mp4) | [arm_collision](../../../../runs/p7-usb-20260927/L1/sac_human/600000001.mp4) |
| bc_dual_reference | [success](../../../../runs/p7-usb-20260927/L1/bc_dual_reference/600000000.mp4) | [success](../../../../runs/p7-usb-20260927/L1/bc_dual_reference/600000001.mp4) |

复现入口与统计口径见 [操作说明](../../../usb-p7-evaluation.md)。原始逐步 JSONL 留在 `runs/p7-usb-20260927/L1/`；模型与数据留在忽略版本控制的 `runs/`，未复制进文档目录。

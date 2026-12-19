# 阶段 4：扩大数据、BC 与两轮 SAC

实验根目录：[`runs/luoshi_mujoco/cad-cameras-20261025/`](../../../../runs/luoshi_mujoco/cad-cameras-20261025/)。使用厂家 AG95 CAD、两腕 D405、固定 ZED Mini、72 cm 桌面母口与中央立柱安装。数据身份 `luoshi-ar5-table72-ag160-d405-zedmini-mujoco-v4`，SHA-256 `eb0106e0ae79b3fed33dec710f3a3d899c06efe431290d547378bf148eeefc30`。

## 数据与训练量

| 阶段 | 数量 | 保存位置 |
|---|---|---|
| 自动专家示教 | **400 回合**：train 320 / validation 40 / test 40；15,497 / 1,965 / 1,949 transitions，共 **19,411** | [dataset/manifest.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/dataset/manifest.json) |
| BC | **10,000 次更新**，batch 64；按验证 action MSE 选出 step **9700** | [bc/report.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/bc/report.json) |
| 第一轮策略 + 脚本纠正 | 80 回合，4,681 transitions；policy 3,319、scripted_expert 1,362，79 回合发生纠正 | [hil-round1/replay](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round1/replay) |
| 第一轮 SAC | BC 初始化，**3,000 次更新** | [hil-round1/report.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round1/report.json) |
| 第二轮策略 + 脚本纠正 | 60 回合，3,613 transitions；policy 2,700、scripted_expert 913，59 回合发生纠正 | [hil-round2/replay](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round2/replay) |
| 第二轮 SAC | 继承第一轮参数与优化器，再更新 **6,000 次**，累计 **9,000** | [hil-round2/report.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round2/report.json) |

相比上一版 80 回合、BC 2,000、SAC 400，本轮示教扩大 5 倍、BC 更新 5 倍、SAC 更新 22.5 倍。初始偏差范围也扩大，具体见 [控制方案](03-approach-and-insertion.md)。旧版模型/相机不同，不能只凭两份成功率把模型更换的效果归因于训练量。

**没有真人参与本轮采集。** 两轮共 140 回合、8,294 online transitions，其中 2,275 条脚本纠正，human=0。`buffer/` 存完整实际执行序列，`demo_buffer/` 存纠正子集，`commits/` 关联并校验两者；基础示教在单独 dataset。纠正触发于近孔位置/角度偏差或 60 步预算，使用仿真真值与专家逻辑，接管后保持到终局；它验证接管数据/学习回环，不能代表真人接管反应、交还表现或实机鲁棒性。

## 训练方案与隔离

策略输入三幅 128×128 RGB 和 105D 状态；桌面任务学习左臂 6D 动作，执行/归档扩展为 12D，右臂恒零。编码器为 small-CNN。母口位置固定，状态含已标定运动学信息，因此这不是“只有视觉、任意目标位置”的测试，也未用消融实验证明三台相机各自贡献。

BC 验证 MSE 从 **0.726042 → 0.000334798**（step 9700）；选模只使用验证 MSE。320 个训练 seed 为 1000–1319，验证 2000–2039，留存测试 3000–3039；评估 rollout 4000–4049 / 6000–6049，HIL 采集 5000–5079 / 5200–5259，恢复另测 7000–7049。划分按回合，训练与评估 seed 不重叠。

SAC 使用 BC actor 初始化、几何 potential shaping 与成功/失败奖励，batch 中基础示教 50%、当前轮 online 25%、当前轮 correction 25%。第二轮保留优化器，采样使用新一轮数据；第一轮 replay 仍留存，没有删除。actor 学习率 `3e-6`，BC anchor 权重 **100**，属于保守的 BC 引导 SAC；不得称作无先验、仅稀疏真实奖励的端到端 RL。

## 实测效果

| 策略 | 标准分布，无接管 | 两倍偏差，无接管 |
|---|---:|---:|
| BC，step 9700 | **50/50** | **46/50** |
| SAC，累计 3000 | **50/50** | **46/50** |
| SAC，累计 9000 | **50/50** | **46/50** |

**更多 SAC 暂未提高成功率。** 三者两倍偏差均失败于 seeds 6033、6036、6037、6040；公头在孔口附近横向偏差尚未消除，180 步超时，未完成入孔，不是成功标签被漏记。BC 对应末端横向误差约 1.33–4.30 mm。保留一个 [失败视频](../../../../runs/luoshi_mujoco/cad-cameras-20261025/videos/bc-challenge-failure-6036.mp4)，不只展示成功样本。该分布下一步应补失败附近的纠正与对准数据，再做独立评估；不靠无差别继续加更新次数来宣称改善。

常规与挑战评估各阶段使用同一批 seed 便于对比；冻结最终 SAC 后用新进程恢复并另测 50 个标准 seed，结果 **50/50**，见 [final-restored/report.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/final-restored/report.json)。这仍是固定仿真域的有限测试，不代表真实 USB 公差、摩擦、可变夹持或相机误差下的成功率。

![本轮训练与评估](../../../../runs/luoshi_mujoco/cad-cameras-20261025/training-results.png)

## 检查、视频与恢复

- 20/20 专家物理检查、碰壁与超时反例、三相机安装/可见性、双臂持物场景回归通过；159 项综合回归、31 项相机采集回归通过。[regression-final.log](../../../../runs/luoshi_mujoco/cad-cameras-20261025/regression-final.log)、[camera-regression.log](../../../../runs/luoshi_mujoco/cad-cameras-20261025/camera-regression.log)。未运行设备手动 smoke test。
- BC 与两轮 SAC checkpoint 参数/优化器/RNG 恢复通过，actor 和 critic 均有实际参数变化。SAC 第二轮下一次更新比较最大绝对差 `7.45e-9`，在 `atol=1e-6 / rtol=1e-5` 内，**并非逐位相等**；检查定义与原始值保留在 report。
- [脚本接管回放](../../../../runs/luoshi_mujoco/cad-cameras-20261025/videos/scripted-takeover-5000.mp4) 和失败回放按归档执行动作重新积分，最大状态差均为 **0**；不是另外挑一条专家轨迹替代。
- [完整接近→SAC 视频](../../../../runs/luoshi_mujoco/cad-cameras-20261025/staged-sac/staged-rollout.mp4)：从指定准备姿态 332 步到粗位置，再 52 步自主插入，无交接瞬移，无插入阶段脚本修正。BC 同样通过；只有这一条名义准备姿态的全程演示，不作为 50 次全路径评估。
- [局部 SAC 自主 rollout](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round2/evaluation/rollout-4000.mp4) 从近孔训练初始分布开始，和全程视频区别明确。

## Checkpoint 与重现

保留全部 **190 个 checkpoint**（BC 100、第一轮 SAC 30、第二轮 SAC 60），含模型、优化器、RNG 与配置；逐文件大小/哈希在 [artifact-index.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/artifact-index.json)。不因最后一步训练完成就删除更早候选。

- 最优 BC：[bc/checkpoints/step_00009700](../../../../runs/luoshi_mujoco/cad-cameras-20261025/bc/checkpoints/step_00009700)
- 最终 SAC：[hil-round2/checkpoints/step_00009000](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round2/checkpoints/step_00009000)
- 阶段 1 SAC：[hil-round1/checkpoints/step_00003000](../../../../runs/luoshi_mujoco/cad-cameras-20261025/hil-round1/checkpoints/step_00003000)

在仓库根目录、已激活 `hilserl` 环境执行。训练输出必须用新目录，不覆盖本次产物：

```bash
python scripts/fetch_luoshi_assets.py --check-only
LUOSHI_PYTHON="$(command -v python)" bash scripts/run_luoshi_expanded.sh runs/luoshi_mujoco/cad-cameras-repeat
```

第一条要求缓存已经存在；首次重建资产去掉 `--check-only` 下载固定版本。`run_luoshi_expanded.sh` 顺序检查物理/相机、采集、BC、两轮 SAC、独立恢复评估、连续演示与汇总图；前一阶段失败即停止。原始训练与验收命令的证据已保留，本轮完成后将这些入口并入该复现脚本，没有为了检查脚本再覆盖本次训练。所有 runs 数据均不进 Git；模型缓存通过来源清单重建。实机使用另一套契约和原生 learner，不能直接加载这些权重驱动机器人。

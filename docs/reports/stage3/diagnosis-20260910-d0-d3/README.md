# 阶段三 D0～D3 诊断结果

日期：2026-09-10。依据 [诊断计划](../../../stage3-diagnosis-plan.md) 执行，仅推理与审计，**训练更新 0 次**。原数据和 step=1000 的 checkpoint 未修改。诊断阶段 wall-clock 合计约 302.10 秒。

**D0/D1/D2 完成，D3 拟合门槛失败，停在审查节点。** 当前没有得到新的 BC 闭环成功，也没有把分布偏移或延迟标签直接宣布为唯一根因。

## 实测结果

| 检查 | 结果 |
| --- | --- |
| 原 788 个归档文件、110 个基线源码哈希 | 全部一致 |
| 原 BC、原 20 个 seed | 0/20，全部超时 |
| 冻结 oracle `nubelax.sim_env.scripted_action` | 原条件独立闭环 20/20；源码身份见 manifest |
| 旧 BC 仅改为零延迟 | 0/20；原本零延迟的 6 段对照轨迹逐帧一致 |
| 数据时序与 replay | 360 段、28,488 条全部检查，前后 state/图像一致 |
| 训练集 open-loop | 15,279 条；executed 标签 X/Y RMSE 0.2323/0.2130，门槛为 0.05 |
| 零延迟训练子集 | 84 段、5,345 条；X/Y RMSE 0.2092/0.1937，仍未通过 |
| 分阶段相对误差 | 趋近段 9,689 条，X/Y MSE/方差 0.9111/0.8058；插入段 5,590 条，标签近常数，比例标为不适用 |
| 闭环分布 | BC state/特征超过训练参考阈值的比例为 85.41%/93.19%；oracle 为 1.10%/0.94%，只作关联证据 |
| 安全裁剪审计 | BC 训练示范没有输入或目标裁剪；9,007 条训练命令与执行标签有延迟差异 |
| 诊断工具与媒体 | 5 项针对性检查通过；60 段视频全部解码并核对帧数；20 张动作曲线及分布图已保存 |

## 判断与下一步

BC 在训练数据上已经没有充分拟合横向对准。全部 20 段在第 0 步都有 X/Y 动作相对 oracle 的明显误差；闭环中长期无法对准，部分轨迹过早下降。**应先继续定位训练拟合不足，不能把问题只归为离开示范分布。** 零延迟失败也不能排除延迟训练标签的影响。

下一项是 D3 的只读输入敏感性、逐轴损失和训练/推理路径检查，再据此选择单项标签或预处理对照。本次未执行 D4/D5、增加训练量、增加数据或更换模型。

完整推理、限制及各项统计见 [conclusion.md](../runs/diagnosis-20260910-d0-d3/conclusion.md)。训练集的接触分段使用归档力信号代理，部署分段使用实际接触记录；详情已在结论中注明。

## 证据入口

- [执行结果](../runs/diagnosis-20260910-d0-d3/result.json)、[来源与参数](../runs/diagnosis-20260910-d0-d3/manifest.json)、[耗时](../runs/diagnosis-20260910-d0-d3/wall-clock.jsonl)。
- [oracle](../runs/diagnosis-20260910-d0-d3/oracle.json)、[零延迟对照](../runs/diagnosis-20260910-d0-d3/zero-delay.json)、[时序审计](../runs/diagnosis-20260910-d0-d3/timing-audit.json)。
- [训练集误差](../runs/diagnosis-20260910-d0-d3/open-loop/train.json)、[验证集误差](../runs/diagnosis-20260910-d0-d3/open-loop/validation.json)。
- [seed 10000 动作曲线](../runs/diagnosis-20260910-d0-d3/plots/actions-10000.png)、[动作分布](../runs/diagnosis-20260910-d0-d3/plots/action-distributions.png)、[状态与特征分布统计](../runs/diagnosis-20260910-d0-d3/distribution/state-and-features.json)。

全量证据约 154 MiB，位于 `docs/reports/stage3/runs/diagnosis-20260910-d0-d3/`，被 `docs/reports/stage3/.gitignore` 排除。Git 报告目录仅保留本 README 和 `files.sha256`，详细 JSON、数组、视频、日志均在 runs；仅克隆 Git 不能获得这些大体积产物。本次未 commit/push。

最终清单包含 223 个产物、161,381,909 字节，SHA-256 全量检查通过。`nobody` 账户读取并校验当时的全部 222 个产物通过，随后生成的 [readability.log](../runs/diagnosis-20260910-d0-d3/readability.log) 也已检查跨账户可读并加入清单。交付时核对的 114 个基线/诊断源码及计划文件哈希与执行时记录一致；后续修订的计划须与下述历史快照区分。

## 审查补充：D3.5 规划

本节为 D0～D3 完成后的文档补充，原 `conclusion.md` 和 223 项产物及清单保持不变。原执行计划已另存为 [历史快照](../runs/diagnosis-review-20260910/plan-at-d0-d3.md)，哈希对应原 manifest；[当前计划](../../../stage3-diagnosis-plan.md) 新增 D3.5 的证据、判据及训练干预边界，尚未执行这些新增训练。

“5 项针对性检查”对应 [test_stage3_diagnosis.py](../../../../tests/test_stage3_diagnosis.py) 中：

1. `test_oracle_does_not_advance_state_or_queue`：oracle 调用不推进物理状态/队列，不改观测。
2. `test_delay_and_safety_prediction`：delay=0/1/2 下，超动作范围输入的裁剪与预期执行动作一致。
3. `test_pair_rejects_extra_physics_change`：零延迟配对检查能拒绝额外摩擦变化。
4. `test_constant_actions_do_not_produce_infinite_relative_error`：近常数标签的误差/方差不产生无穷值。
5. `test_nearest_reference_excludes_same_episode`：最近邻参考排除同 episode 样本。

`9007/15279=58.95%` 是训练命令与执行标签差异的直接覆盖面积，也是标签单变量实验的切入点；不是错误标签率或已归因的失败比例。

本次只读复核：全训练集 X/Y 的 `|a|>0.9` 比例为 4.20%/4.04%，趋近段为 6.62%/6.37%；现有头为 raw 对角高斯、环境再 clip，不能直接套用“大量贴边导致 tanh 输出均值化”的解释。原日志没有逐轴历史，只有 500/1000 步 checkpoint 可供只读补评。RMSE 使用归一化动作单位，X/Y 的 0.2323/0.2130 对应约 0.465/0.426 mm 的单步目标增量误差。

## 复现

在仓库根目录使用原 hilserl 环境执行。脚本自动创建新运行目录，禁止覆盖已有证据；无需机器人或 DISPLAY。入口为 `scripts/stage3_diagnosis.py`，统计和图表实现为 `scripts/stage3_diagnosis_metrics.py`。

```bash
/opt/conda/envs/hilserl/bin/python -B scripts/stage3_diagnosis.py
sha256sum -c docs/reports/stage3/diagnosis-20260910-d0-d3/files.sha256
```

退出码 0 表示诊断完整执行；D3 是否达标需读取 `result.json` 中的阶段门槛，不能将诊断完成当作策略达标。

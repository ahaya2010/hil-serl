# USB A/B P7 评估

P7 先验证关闭接管后的自主插入能力。2026-09-27 首轮范围是 **P7a 的 L1 单训练 seed 对照**，不是完整 P7，也不等同于连续 A/B 搬运、拔出和 20 次循环。

本轮冻结文件在 `runs/p7-usb-20260927/protocol.json`。100 个新场景使用相同 reset seed，A/B 各 50 个；默认 `wrist_1`、`wrist_2` 双相机，128×128 RGB，单回合最多 220 步。网络输入只有相机和机械臂传感状态；物理孔座几何仅用于判定、审计和单列的特权专家基线。每次插入独立 reset，不使用连续演示中的脚本转场或拔出。

## 对照及选择规则

| 名称 | 模型来源 | 用途 |
| --- | --- | --- |
| random | 固定种子的均匀随机动作 | 难度基线 |
| expert | `USBScriptedProvider`，直接作为被测策略 | 特权几何专家，检查可完成性 |
| bc_shared | A/B 同一 BC，ResNet pretrained，训练 10,000 次更新 | 同训练示范、encoder、原始状态与图像裁剪的监督基线 |
| sac_none | 无纠正，10,000 环境步 / 1,000 外层更新 | 在线 RL 对照 |
| sac_scripted | P5 `acceptance-001` 相同预算 | 脚本纠正训练后的自主策略 |
| sac_human | `mouse-human-003` 最后确认保存点 | 人工作业后策略，描述性参考 |
| bc_dual_reference | 原 A/B 各一个 30,000 步 BC | 旧分孔策略参考，编码器及归一化不同 |

BC 检查点只按独立 validation 集动作 MSE 最低值选取，每 1,000 次更新验证一次，不按测试成功率选取。新训练集与 P5 训练集的 pickle SHA256 完全相同：192 个训练回合、18,977 个 transition；单独合并的 validation 为 24 个回合、2,370 个 transition。BC 和 SAC 的策略头结构、训练目标不同，不声称所有网络参数相同。

SAC none/scripted 的初始化 seed、示范、encoder、reset seed 范围、batch、环境步和更新数等均由入口检查一致。真人模型有额外更新及偏置练习经历，不能作为等预算因果对照；原分孔 BC 也不属于同编码器对照。
原分孔 BC 根据已知目标 A/B 选择对应模型；共享 BC 与 SAC 则始终使用同一网络。前者不能证明自主选择目标母口。

## 执行

使用 `hilserl` Python 3.10；无窗口、无需键盘接管，MuJoCo EGL 和 CUDA 执行。先完成训练，然后绑定最终检查点并运行：

```bash
conda activate hilserl
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MUJOCO_GL=egl
export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false

python scripts/run_usb_p7.py \
  --run-dir runs/p7-usb-20260927 \
  --scripted-run runs/usb-online-20260927/acceptance-001 \
  --human-run runs/usb-online-20260927/mouse-human-003 \
  --bc-a runs/usb-dual-20260927/bc-a-001/checkpoints/step_00030000 \
  --bc-b runs/usb-dual-20260927/bc-b-001/checkpoints/step_00030000 \
  --workers 3
```

入口拒绝覆盖已有绑定/评估记录。新实验应建立新目录，训练前冻结自己的 protocol；不要修改本次测试种子或检查点来追求更高成功率。`run_usb_p7.py` 要求目录内已完成 `bc-shared-001` 和 `sac-none-001`，它不隐式启动训练。

控制进程中断后，可给原命令加 `--resume`：先确认绑定的模型、协议和评估代码完全未变，再保留完成的报告、等待仍在运行的评估子进程，仅启动尚未开始的策略。已有不完整目录且没有对应进程时会报错，不会删除失败或重新抽取场景。`--workers` 可设 1–7，应按本机内存和显存选择；并发度不改变模型、种子或物理步进。

入口先对每种策略运行两个单独的 development seed，只验证接口、记录和无接管；开发场景的动作成功与否不会改变模型或参数。接口无异常后才运行正式测试。`bindings.json` 固定模型文件、元数据、评估代码和协议的 SHA256。若程序异常，回合仍计入失败分母，并单独标记评估有效性。

单独复查一个已绑定策略可用新输出目录：

```bash
python scripts/evaluate_usb_p7.py \
  --protocol runs/p7-usb-20260927/protocol.json \
  --bindings runs/p7-usb-20260927/bindings.json \
  --policy sac_human --output runs/p7-usb-recheck-human
```

重复运行已知测试场景属于复现，不是新的独立验证。

## 输出和边界

总览为运行目录 `README.md`、`report.json`；每策略的 `L1/<policy>/report.json` 包含总体及 A/B 成功率、95% Wilson 区间、成功耗时、峰值力、终止原因、异常和接管统计。每回合 JSONL 记录输入图像摘要、机器人状态、模型动作、实际执行动作及终止原因；首个 A/B 回合保存真实默认双相机视频。

`status=completed` 表示评估执行有效；`engineering_target_met` 才表示本条件成功率达到 80%。二者不可混用。力阈值 10 N 是触发终止的阈值，物理子步中测得的峰值可能超过它，不是把接触力截断为 10 N。
峰值力统计来自工具接触（单接触峰值与工具合力范数取大值），不是所有机械臂连杆的接触力；`arm_collision` 另按连杆接触超过 0.1 N 判定。因此机械臂碰撞回合的工具峰值力仍可能为零。

本轮记录审计入口为 `python scripts/audit_usb_p7.py --run-dir runs/p7-usb-20260927`。
它检查逐步动作、无接管、模型哈希、配对场景/机器人初始状态和视频帧数，并单独记录初始图像的字节一致性。
本次状态为 `passed_with_rendering_note`：12 个 seed 的腕部图像哈希存在差异；9 个事后复现为最大 1 灰度级的小范围变化，另 3 个未完整复现。
详见 [结果与限制](reports/sim/usb-p7-20260927/README.md)。不通过删减回合、替换图像或改变成功判据消除这项备注。

以下仍需独立完成：P7b 至少三个训练 seed 的长预算对照；L2、孔座位姿、相机/照明与夹持偏置迁移诊断；若要声称视觉贡献，还需同预算 state-only 重训对照。图像确实进入网络不等于模型已经学会识别母口。没有真机时，也不能验证真实控制延迟、接触响应或声称完成真机迁移。

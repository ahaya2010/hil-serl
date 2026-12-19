# USB 偏位恢复 SAC/RLPD 训练

使用 `runs/usb-recovery-20261016/dataset-001/` 的训练切分，从随机初始化的 SAC
开始训练。没有加载旧 BC/SAC 权重；视觉编码器使用原工程的预训练 ResNet。
这是仿真训练，不连接真机。

## 数据和环境

- demo replay：48 个训练回合中的 5,602 条脚本模拟接管纠正。
- online replay 初始内容：同 48 回合的 8,094 条完整 transition，包含接管前错误动作和纠正。
- 新交互采用实际策略采样动作，`intervention=none`，不额外生成脚本/真人接管。
- 每个 batch 32 条，online/demo 各 16 条。两缓冲区有意包含重叠纠正样本，这是 RLPD 采样设计。
- 训练环境使用数据集的 400 步上限、相同物理和成功判据，A/B 交替，
  小/中/大偏位按 6 个连续种子覆盖全部组合，随机方向和小角度扰动同采集分布。
- 严格排除 6 个 validation 和 6 个 test 回合。初始化 replay、数据集和配置均校验哈希；
  恢复训练还检查 reset 分布和初始化 replay manifest 哈希。

## 运行

Python 3.10 `hilserl` 环境，在仓库根目录执行；输出目录须不存在：

```bash
python scripts/reproduce_sim.py \
  --exp-name usb_dual_online \
  --demo-path runs/usb-recovery-20261016/dataset-001/corrections_train.pkl \
  --task-config runs/usb-recovery-20261016/dataset-001/config.json \
  --prefill-recovery-replay --reset-distribution recovery \
  --run-dir runs/usb-recovery-20261016/train-sac-001 \
  --actor-steps 10000 --learner-iterations 3000 --training-starts 500 \
  --buffer-period 1000 --batch-size 32 --intervention none \
  --min-wall-seconds 0 --reset-seed-base 817100000 --session-timeout 3600
```

每次外层更新进行一次 critic 更新和一次 critic/actor/temperature 联合更新，
因此总计 6,000 个 optimizer state step，actor 更新 3,000 次。训练预算预先确定，
最终使用最后保存点；不根据测试集挑选检查点。每 1,000 条新交互保存双方确认的完整状态。

正式训练前的 `train-preflight-001` 完成 300 条新交互、30 次外层/60 次 optimizer 更新，
完整保存/恢复一致。独立审计从实际 online/demo 缓冲区各抽样 64 条，图像、动作和标记全部匹配。
短预检种子为 817000000 起；正式训练使用独立的 817100000 起种子，不恢复短预检权重。

## 独立评估

训练前保存 `runs/usb-recovery-20261016/evaluation-protocol-001.json`：
818000000–818000029 共 30 个全新种子，每个工位/偏位组合 5 回合，最多 400 步。
确定性策略动作，无专家兜底、无人工接管。前六回合记录双相机视频，其余保留逐步输入摘要与动作。

```bash
JAX_PLATFORMS=cpu python scripts/audit_sim_online.py \
  --run-dir runs/usb-recovery-20261016/train-sac-resumed-001
JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false \
  python scripts/evaluate_usb_recovery.py \
  --run-dir runs/usb-recovery-20261016/train-sac-resumed-001 \
  --protocol runs/usb-recovery-20261016/evaluation-protocol-001.json \
  --output runs/usb-recovery-20261016/eval-sac-001
```

报告的 `status=passed` 表示训练/评估流程完成且一致性检查通过，不等于任务成功率达标；
自主插入能力以评估报告的 `successes`、`success_rate` 和终止原因判断。


## 本轮结果

最终运行目录：`runs/usb-recovery-20261016/train-sac-resumed-001/`。
最终模型：`checkpoints/step_00006000/`，包含模型、优化器及随机状态。
累计确认 10,000 条新在线 transition、3,000 次外层更新、6,000 个 optimizer state step。
完整 checkpoint 恢复一致，最终全量回放审计通过，两种实际缓冲区各 64 条采样匹配。
训练曲线为该目录下 `training-curves.png`，排除了中断后未提交的更新。

| 独立自主评估 | 成功 |
| --- | ---: |
| 小偏位 | 0/10 |
| 中偏位 | 0/10 |
| 大偏位 | 0/10 |
| 总计 | 0/30 |

失败原因：7 次力阈值终止、12 次连杆碰撞、11 次几何无效。
无评估异常、无接管。工具接触峰值约 43.45 N；环境中的 10 N 是逐物理子步检测后的
终止阈值，不是硬性力限幅。本轮尚未学会自主偏位恢复；不能从 loss 下降推导出插入能力。
评估明细、逐步记录和前六回合视频在 `runs/usb-recovery-20261016/eval-sac-001/`。

训练中种子 817100087 的初始姿态因接触被环境拒绝，原运行保留 `status=failed`。
从第 6,000 步、第 1,736 次外层更新的完整提交点恢复到新目录，未提交尾部不纳入最终
轨迹/训练曲线。恢复后为此类 reset 拒绝加入显式日志和有限次数的下一种子尝试，
不放宽接触检查、不生成伪 transition。复现该种子确实被拒绝，下一种子可正常 reset；
所有 30 个预定评估种子初始状态有效，评估种子未替换。

最初的审计将执行动作等同于建议动作逐轴裁到 [-1,1]，未考虑控制器实际的工作区
射线限幅，因此报错。审计已改为根据记录位姿和原控制器规则重建执行动作，使用
3e-5 的归一化动作绝对容差吸收 float32 位姿记录误差；增加了合法限幅通过、错误
动作拒绝的回归测试。原失败日志保留，新审计通过，没有修改训练数据。
原有在线相关 7 项测试、新增恢复相关 4 项测试及编译检查通过。

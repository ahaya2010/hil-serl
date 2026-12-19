# USB 偏位与模拟接管数据

该数据集用于 HIL-SERL/RLPD 的失败前状态覆盖与纠正动作学习。所有交互在 MuJoCo
双母口场景中执行，未连接真机。`synthetic=true`、`human_participated=false`、
`intervention_source=scripted`；“模拟接管”不是实际真人操作。

## 场景与采集

A 为竖直母口，B 为水平母口。每个工位分别采集小偏位 2–4 mm、中偏位 8–12 mm、
大偏位 18–25 mm，每组 10 回合，共 60 回合。偏位是母口局部平面内的随机方向径向偏移，
相对于名义工位设置；母口本身仍独立随机，因此真实初始横向误差以 manifest 中
`initial_geometry.lateral_m` 为准。两个姿态扰动分量各在 ±0.035 rad 内采样。

接管前使用明确标注的错误对准脚本向母口接近，不是加载既有训练策略。
小/中偏位在距离口面约 3 mm 或达到 90 步时接管，大偏位在 12–25 步时提前接管。
接管专家先退至约 10 mm 间隙，再对准、插入，直到物理成功或环境终止。
这些是偏位恢复样本，不保证每条轨迹都实际撞到孔边。

专家使用母口真值，标记 `privileged_policy=true`；真值不加入策略的 observation。
双路 128×128 RGB、19 维状态、6 维动作和 20 Hz 控制接口保持现有格式。
所有动作通过底层力矩控制器执行。回合中不重置、不瞬移、不修改成功判据。
成功仍需插深 ≥8.5 mm、横向误差 ≤0.35 mm、角度约束和持续保持 0.2 秒。
仅将回合预算从 220 步扩大到 400 步，并保存独立 config 及其哈希；保护阈值不变。

复现（仓库根目录、`hilserl` 环境）：

```bash
python scripts/collect_usb_recovery.py \
  --output runs/usb-recovery/new-dataset --per-case 10 --seed-base 816000000
JAX_PLATFORMS=cpu python scripts/verify_usb_recovery.py runs/usb-recovery/new-dataset --physics
python scripts/preview_usb_recovery.py runs/usb-recovery/new-dataset
```

输出路径必须不存在。正式数据使用 `816000000` 起的 60 个种子，小批预检使用
`815000000` 起的 6 个种子。每个工位/偏位组合的前 8 回合训练、第 9 回合验证、
第 10 回合测试，共 48/6/6 回合；同一回合不跨切分。失败同样保存，不筛掉失败后重试。

## 文件与接管标注

- `manifest.json`：每回合种子、工位、偏位类别、实际几何、终止原因、文件哈希和接管事件。
  `events` 中的 `takeover_start.step` 是第一条纠正动作的零基下标，`takeover_end.step`
  是末尾排除下标。时间戳为纳秒单位的仿真时钟，并非电脑墙钟。
- `episodes/*.npz`：完整回合，含 N+1 个观测、N 个原建议动作和实际执行动作、纠正动作、
  `has_intervention`、阶段、奖励、terminated/truncated、相机和动作时间戳。
- `online/{train,validation,test}/*.pkl`：完整回合的标准 replay transition 列表，包含接管前
  的错误接近和接管后的恢复。训练只能使用 `online/train`。
- `corrections_train.pkl`、`corrections_validation.pkl`、`corrections_test.pkl`：只包含
  实际执行的接管动作及其前后观测；没有把接管前的错误动作放进示范集。
- `audit.json`：重新读取所有轨迹和导出文件，核对哈希、来源、接管边界、完整图像/动作、
  物理子步和切分；通过现有 learner loader 及实际 memory-efficient replay 采样。
- `preview.mp4`、`preview.json`：六类代表回合的双相机回放，叠加阶段、时间和模拟接管标记。

策略输入只有 `observations`；特权几何、脚本来源和接管时间保存在原始回合/manifest，
不作为学习输入。`policy_actions` 是环境格式沿用的字段名，本数据中实际表示脚本建议动作。

## 接入 HIL-SERL

标准 transition 字段为 `observations`、`next_observations`、`actions`、`rewards`、
`masks`、`dones`。`actions` 始终为实际执行动作，不是被接管覆盖的建议动作。
奖励为物理成功时的稀疏 1，否则 0。物理终止的 mask 为 0；时间截断的 mask 为 1，保留 bootstrap。

完整轨迹导出保留实际回合边界。纠正集遵循现有 `actor_env_intvn` 约定，每条的
`dones=True` 用于独立存储图像前后帧，避免非连续纠正片段串帧；它不代表每步物理终止，
`masks` 仍按原物理终止计算。要分析实际 terminated/truncated，读取 NPZ。

`corrections_train.pkl` 可经现有
`serl_launcher.utils.offline_training.load_demonstrations(path, expected_split='train')`
加载；也符合 `examples/train_rlpd.py` 的 `--demo_path` 列表格式。
完整训练轨迹应加载进 online replay，纠正集加载进 demo replay；不要把完整轨迹作为 BC 示范。
验证/测试集不进入训练 replay。

本数据的 400 步配置与默认 `usb_dual_online` 的 220 步配置哈希不同。
训练入口现已支持 `--task-config`、`--reset-distribution recovery` 和
`--prefill-recovery-replay`，显式采用这份配置并预载完整训练轨迹，仍严格检查哈希。
采集结果本身不证明 SAC 已学会偏位恢复；训练及独立评估结果另记。

## 2026-10-16 首批结果

正式目录：`runs/usb-recovery-20261016/dataset-001/`。
60/60 回合由脚本接管后插入成功，共 10,138 条真实仿真 transition，其中接管纠正
7,032 条、接管前动作 3,106 条。训练/验证/测试的纠正条数为 5,602 / 689 / 741。
采集与导出用时约 370 秒，数据约 3.3 GiB。

| 类别 | 回合数 | 实际初始横向误差范围 | 接管时刻（仿真时钟） |
| --- | ---: | ---: | ---: |
| 小偏位 | 20 | 1.39–4.25 mm | 2.70–4.30 s |
| 中偏位 | 20 | 8.13–12.86 mm | 2.80–4.25 s |
| 大偏位 | 20 | 17.76–25.91 mm | 0.80–1.45 s |

本批最大回合长度 211 步，均未触及 400 步上限。工具接触峰值均为 0 N；
这是接触前纠正偏位的数据，不是受力卡住、碰撞后拔出恢复数据。
60/60 表示该脚本专家在这些采集场景中的恢复结果，不是学习策略的独立测试成功率。

正式审计通过：逐条核对全部 10,138 条 transition 与 7,032 条纠正导出；60 个回合各抽一条
纠正动作通过真实 replay buffer 图像/动作采样核验。六类各一条轨迹从相同 reset 重新
执行记录动作，状态、执行动作、奖励、终止标记与仿真时间全部匹配。
回放视频包含六类代表轨迹、共 1,011 帧，全部解码通过。
原有 `tests.test_sim_episode_data` 的 5 项测试和新增脚本编译检查通过。

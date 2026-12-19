# MuJoCo episode 采集与回放（P3）

在 P0 的 `hilserl` Python 3.10 环境、仓库根目录执行。模型缺失时先运行 `python scripts/fetch_sim_assets.py`。采集使用 EGL，不连接 ROS、相机设备或机器人。

```bash
python scripts/collect_sim_demos.py --exp-name nubelax_sim --provider scripted \
  --negative-mode near-miss --successes 60 --failures 40 --max-attempts 500 \
  --seed 42 --output runs/sim/data-new --split 0.70,0.15,0.15
python scripts/verify_sim_dataset.py --dataset runs/sim/data-new \
  --run-dir runs/sim/data-new-audit
```

输出目录必须不存在。程序先用独立的 20 个 seed 验证分阶段专家，成功率至少 90% 才采集。专家依次接近、对准、低速插入；异常接触时提供小范围搜索和回撤路径。所有运动只经 `env.step`，不修改物理状态或成功标志。它使用几何真值，来源记为 `scripted`，不表示视觉策略性能。L1 正常成功轨迹不一定触发搜索/回撤。

六类失败按配额均分，每类至少五条：

| 类型 | 生成方法 | 预期结束 |
| --- | --- | --- |
| side_stuck | 横向偏移 13.5～14.5 mm，低速下降接触孔座后保持向内命令 | stagnation |
| orientation | 姿态故意偏转约 3.7～4.9°，停在孔口上方 3 mm | time_limit |
| shallow | 对准后停在深度 9～11 mm | time_limit |
| outside | 孔外下降，轻推接触后保持；未使用卡滞所需的较强持续命令 | time_limit |
| timeout | 初始位置零动作保持 | time_limit |
| over_force | 孔外向下满幅动作 | force_limit |

姿态错误例同时包含提前停止，不能当作仅改变姿态的因果对照。侧向卡住例是孔缘受阻，不代表已经验证孔内复杂楔紧。过力阈值为仿真终止触发值，冲击可超调；不用于真机限力验收。这些负例是单独的诊断分布，不能解释为 L1 随机策略的自然失败率。没有禁用碰撞或改写终止结果。

每次尝试写入 `attempts/`。未达到预期结束类型的完整 episode 仍保留为 unexpected 类，不充抵原类型配额；基础设施错误单列。达到 max-attempts 仍不足配额或发生基础设施错误时返回非零，manifest 标记 failed。不要把失败目录作为完成的数据集使用。

## 产物与数据语义

- `manifest.json`：所有完成的 episode、类型/终止原因、配额、尝试、错误、配置/模型哈希、示范导出索引。
- `episodes/<uuid>.npz`：每回合独立、压缩且不依赖 pickle 的完整记录；先写同目录临时文件、flush/fsync，再原子 rename。写入失败清理临时文件，不发布不完整回合。
- `seed_manifest.json`：互不重叠的预检 seed、采集尝试 seed、100 个最终评估预留 seed。预留 seed 不在 P3 执行。
- `split_manifest.json`：按成功/六类负例分层，以整个 episode 分配 train/validation/test。固定 root seed 可重复生成；近邻帧不会跨集合。
- `bc_train.pkl`、`bc_validation.pkl`、`bc_test.pkl`：标准 transition list，只有成功回合；顺序及每回合的 start/stop 索引记录在 manifest。保留零动作和保持动作，不做动作幅值筛除。用于现有 replay，不要求改 SAC。
- `classifier_manifest.json`：按相同 episode split 指定观测索引。标签属于该索引的物理状态；仅成功终帧为正例，之前的接近帧仍为负例。P3 的 60 条成功轨迹只有 60 个独立正终帧，达不到 P4 分类器数据规模要求。
- `videos/`：每类一个双视角样例，由真实保存的 128×128 RGB 观测合成，20 fps，包含 reset 和终帧，不重新渲染代替录制图像。
- `config.json`、`model-source.json`、`scene.xml`：任务/模型来源和生成场景。模型网格使用 P1 固定资产缓存，换机器可按来源校验下载。

NPZ 用 `obs_state`、`obs_wrist_1`、`obs_wrist_2` 保存 **T+1** 个观测（reset 至终帧），避免逐步重复存储相邻图像。第 i 条 transition 的 observations 是索引 i，next_observations 是 i+1；读取函数在 `nubelax_sim.episode_data.transitions`。图像为 `(T+1,1,128,128,3)` uint8 RGB；状态为 `(T+1,1,19)` float32。

动作数组为 T×6：`policy_actions` 是脚本提出的动作，`executed_actions` 是控制器接纳的归一化命令。`intervention_actions` 与 `has_intervention` 联用，未接管时占位零不代表发生接管；本批自动专家直接控制，无人工接管。`actual_tcp_delta` 是前后实测 TCP 的基坐标 XYZ 差及左乘旋转向量，来源为保存的 float32 状态，不是接纳命令的别名。

`rewards`、`terminated`、`truncated`、`phases`、动作/观测/两路相机的整数纳秒时间戳同时保存。相机与状态在同步仿真时钟，动作时间对应前一观测，后继观测对应动作执行后的时刻；不声称实机具备零采集延迟。控制器明确拒绝命令、零物理子步且立即失败的 transition 允许前后时间戳相等；其他正常 transition 必须时间前进。`metadata_json` 保存 schema、工具任务版本、配置/模型哈希、seed、随机参数、reset 选项和 reset 相机标定。`infos_json` 保存各时刻的几何、力、接纳动作、时间戳和终止信息。

## 回放与审计

```bash
# 从 manifest 选择一个 episode 文件；输出目录必须新建。
python scripts/replay_sim_episode.py \
  --episode runs/sim/data-new/episodes/EPISODE_ID.npz \
  --output runs/sim/replay-new --physics
# 需要实际 MuJoCo 窗口时追加 --window。
```

不加 `--physics` 时按原记录图像导出视频；加上后，以记录的 seed/reset 选项重置 MuJoCo，重新执行动作，每步比较状态、图像、接纳动作、奖励、终止和时间戳，不向 qpos 注入录像状态。物理状态允许绝对误差 1e-5，GPU RGB 允许 1 LSB；均在报告中给出实测最大差。窗口回放应在独立进程使用 GLFW。

全量审计检查文件哈希、完整 episode 边界、时序、标签、seed/split 隔离，以及导出 pickle 的每一条 transition；再把成功训练轨迹插入原 `MemoryEfficientReplayBuffer`，抽样核对前后图像与动作/masks，最后仅选训练集每类一个 episode 做物理回放。P3 验证测试集文件完整性，不用测试集调策略或选择超参数。

后续分类器采集可用 `--dataset classifier --successes 300 --failures 100 --seed 1042`，它使用独立 seed 命名空间；P3 不自动执行这批采集或启动训练。不同数据集实际合并时仍应检查 seed 清单不重叠。

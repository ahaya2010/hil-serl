# P3 仿真数据采集与回放验收

2026-09-20，P3 通过。已采集 **100 个独立 episode：60 成功、40 失败，共 13,055 条 transition**；实现原子录制、分层切分、成功示范导出、观测视频与 MuJoCo 动作回放。完整数据位于 `runs/p3/data-001/`，约 1.5 GiB。未启动 P4 BC/分类器训练。

## 数据组成

| 类别 | 数量 | 预期终止 |
| --- | ---: | --- |
| 成功插入 | 60 | success |
| 侧向偏移后孔缘卡住 | 7 | stagnation |
| 姿态错误且提前停下 | 7 | time_limit |
| 浅插 | 7 | time_limit |
| 孔外下降接触 | 7 | time_limit |
| 原位超时 | 6 | time_limit |
| 孔外过力 | 6 | force_limit |

独立 20-seed 专家预检 **20/20 成功**，之后 100 次采集恰好满足全部配额，无 unexpected episode，无基础设施错误。总采集/压缩/导出耗时约 416 s；预检未计入 100 条数据。完整[采集清单](dataset-manifest.json)与[日志](collection.log)保留所有尝试。

专家通过正常 `env.step` 执行接近、姿态/XY 对准和低速插入，具备有界搜索/回撤分支；本批 L1 中未触发恢复分支，因此不宣称完成恢复能力验收。失败生成器通过控制命令/提前停止/显式 reset 偏移产生负例，未关闭碰撞、瞬移或修改成功标志。负例分布及限制见[数据说明](../../../simulation-data.md)。60/100 是人为采集配额，不能当作自主策略成功率。

## 切分与训练入口

| 集合 | 全部 episode | 成功 / 失败 | 成功示范 transition |
| --- | ---: | ---: | ---: |
| train | 70 | 42 / 28 | 4645 |
| validation | 15 | 9 / 6 | 995 |
| test | 15 | 9 / 6 | 996 |

按 episode 和场景分层，固定 root seed 42；[split 清单](split-manifest.json)与[seed 清单](seed-manifest.json)可审计。100 个最终评估 seed 单独预留，未运行。物理回放只选择训练集；测试集仅检查完整性和标签，不参与策略选择。

后续 BC 使用 `runs/p3/data-001/bc_train.pkl` 和 `bc_validation.pkl`，仅包含成功示范；`bc_test.pkl` 留给最终评价。失败轨迹保留在各自 NPZ 中，不混入初始 demo buffer。原始数据保留 1200 条零命令，不以动作幅值删除保持/等待。

每条 transition 的动作是实际接纳命令；另存脚本提出动作、接管占位/标志、实测 TCP 位移、两类 done、reward 和动作/观测/相机时间戳。双视角 RGB 和状态按 T+1 帧保存，显式重建 obs[i] → next_obs[i+1]。每回合包含 seed、随机参数、任务/schema/模型版本、相机标定与逐步 info。细节和读取接口见[数据格式](../../../simulation-data.md)。

分类器清单严格将标签附在对应观测：本批仅有 60 个独立成功终帧（train 42 / validation 9 / test 9），不能用于宣称达到 P4 分类器规模或可靠性门槛。失败类中的姿态错误同时包含提前停止，不能作为单因素姿态对照；孔缘卡住不代表复杂孔内楔紧。后续分类器应按计划另采独立数据。

## 验收证据

- **全量数据审计通过**：[报告](audit-report.json)。核对每个 NPZ 哈希、shape/dtype、时间戳、边界、位移、标签、seed 隔离，以及全部 6636 条成功示范导出 transition 的图像/状态/动作/reward/masks。
- **原 replay 兼容通过**：两条完整成功训练轨迹插入原 `MemoryEfficientReplayBuffer`，抽样 32 条逐字段匹配，前后图像没有错帧或跨 episode 串联。
- **七类 MuJoCo 回放通过**：重新 reset 后只执行记录命令，不回填 qpos；每类一条训练 episode，逐步状态误差最大 **0**，RGB 差最大 **1 LSB**，动作、奖励、终止原因、时间戳一致。
- **录制测试 5/5**：[日志](episode-tests.log)。覆盖零动作/接管记录、时间戳篡改、episode 边界、零时长命令拒绝、失败原子写入、不覆盖既有文件、分层 split。
- **P2 任务回归 12/12**：[日志](p2-regression.log)。P2 控制/任务规则未修改。
- **配额失败路径通过**：[记录](quota-failure.json)。设置 max-attempts=1，仅收集 1 个成功后返回 exit code 1，manifest=failed，没有伪报完成。
- 原始图像视频 CLI 导出通过；[模型 40 文件校验](assets-check.log)、受影响 Python compileall、`git diff --check` 通过。

以下为训练集七类样例，每行从左至右为 reset / 中间 / 终帧，每格含腕部与全局两视角。已检查图像，插入终态存在工具遮挡；P4 仍需单独验证单帧视觉标签的可观测性。

![七类训练样例](training-scenarios.png)

## 复现与归档

在 P0 `hilserl` 环境，仓库根目录运行，所有输出目录必须新建：

```bash
python scripts/collect_sim_demos.py --exp-name nubelax_sim --provider scripted \
  --negative-mode near-miss --successes 60 --failures 40 --max-attempts 150 \
  --seed 42 --output runs/p3/new-data --split 0.70,0.15,0.15
python scripts/verify_sim_dataset.py --dataset runs/p3/new-data \
  --run-dir runs/p3/new-audit
python -m unittest discover -s tests -p test_sim_episode_data.py -v
```

窗口或离线回放使用 `scripts/replay_sim_episode.py --episode <npz> --output <new-dir> --physics`；追加 `--window` 打开 MuJoCo 窗口。只播放原始 RGB 时省略 `--physics`。七类视频在 `runs/p3/data-001/videos/`。

源码与依赖/模型快照为 `runs/p3/source-snapshot.tar.gz`，哈希见 [source-manifest.json](source-manifest.json)。大数据、视频和 pickle 保持在被忽略的 `runs/` 下，不加入源码仓库。源码快照不包含整套数据；迁移数据需一并复制 `runs/p3/data-001/` 并重新运行审计。本阶段未提交 Git，保留原有工作区修改。

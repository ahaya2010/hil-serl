# 第 6～9 天：无头仿真与离线训练

## 运行入口

在仓库根目录使用既有 `hilserl` 环境：

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate hilserl
python -m pip install -r environment/requirements-sim.txt
export PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/verify_stage3.py
```

脚本依次执行真实 MuJoCo/EGL 测试、360 个 episode 采集、1000 次 BC 更新和 500 次奖励分类器更新。需要可用 NVIDIA GPU；不需要显示器、X11、ROS 或真机。程序打印本次报告和产物目录，失败返回非零。

分项复现使用同一运行目录：

```bash
python -m unittest discover -s tests -p test_stage3.py -v
python scripts/stage3_pipeline.py collect --run-dir /path/to/new-run
python scripts/stage3_pipeline.py bc --run-dir /path/to/new-run --bc-steps 1000
python scripts/stage3_pipeline.py classifier --run-dir /path/to/new-run --classifier-steps 500
```

采集必须使用新目录。`verify_stage3.py --report-dir <旧报告目录> --resume` 允许复用已有阶段结果，报告会标为 `reused`；这种运行不称为全部阶段从零复现。模型训练和数据生成子进程默认各有 1200 s 超时，资源竞争导致超时须查看该阶段日志。

## 模型与控制

源模型为 `serl_robot_infra/nubelax/assets/peg_in_hole.xml`，环境实现为 `nubelax/sim_env.py`。圆柱 peg 半径 8 mm、长度 50 mm；16 个凸 box 组成近似圆孔，孔口高 50 mm。模型使用 MuJoCo 刚体接触与摩擦求解，通过 mocap 目标和 weld 约束驱动自由刚体，模拟笛卡尔位置目标，不是某型号机械臂的关节动力学。

物理时间步 0.002 s，每个策略 step 最多推进 25 个子步，即 20 Hz 仿真控制周期。批量采集按计算能力尽快运行，不按墙上时钟限速。超力时在当前物理子步停止，后续 step 必须 reset。

每个 episode 随机化初始 XY（±14 mm）、roll/pitch（±0.06 rad）、yaw（±0.15 rad）、径向间隙（0.8～1.6 mm）、摩擦（0.3～0.8）和控制延迟（0～2 个策略步）。随机参数与 seed 写入数据清单和 episode reset 事件。

## 观测与终止契约

| 字段 | 约定 |
| --- | --- |
| 动作 | `(6,)` float32，基坐标系 xyz + rotvec 增量，归一化到 `[-1,1]`；尺度为 2 mm / 0.02 rad |
| 夹爪 | 固定，state 最后一维为 0；没有七维可学习夹爪策略 |
| state | `(1,19)`：TCP pose6、velocity6、force3、torque3、gripper1；姿态为 Euler xyz |
| TCP | peg 下端 site，位置以 m、姿态以 rad、速度以 m/s 和 rad/s 表示 |
| 力与力矩 | 由 MuJoCo 接触力转换到世界坐标系并累加，力矩包含接触点相对 TCP 的力臂；不包含真实传感器噪声 |
| 图像 | 两个不同固定视角，`(1,128,128,3)` uint8 BGR，与第二阶段策略输入一致；无深度 |
| 成功 | 插入深度至少 32 mm，XY 误差小于本次径向间隙，roll/pitch 范数小于 0.04 rad，且无过力/越界 |
| 失败 | 接触合力大于 100 N、超工作空间，或 160 步时间上限；阈值仅用于仿真验证 |

`executed_action` 表示延迟队列实际取出并经边界限制后施加的目标增量；刚体实际运动由物理求解决定，记录在下一观测中。该字段不是实测末端位移。时间上限使用 `dones=True, masks=1`，真正终止使用 `masks=0`。

## 数据与训练

`dataset.json` 明确记录每个 episode 的 UUID、seed、随机化参数、训练/验证归属、控制器类型、成功和终止原因。每六个 episode 中一个使用直接下降的失败控制器，其余使用读取仿真状态的规则示范控制器。这些都是合成控制器，不是人工遥操作或已学习策略。

每个 `.npz` 保存 T+1 帧观测与 T 条动作/奖励/终止数据，读取时设置 `allow_pickle=False`。对应 JSONL 记录 UTC、单调时钟、仿真时间、动作原值与实际施加值、状态及硬指标。前三段另保存双视角 PNG 和 MP4。

重新执行归档的物理轨迹并逐帧比较状态与图像：

```bash
python scripts/replay_stage3_episode.py --run-dir /path/to/run \
  --episode 0 --episode 1 --episode 4 --report /tmp/stage3-replay.json
```

重执行使用 JSONL 中的 proposed action，保留原控制延迟；不能将已延迟执行的 action 再次送入延迟队列。直接下降控制器也可能偶然成功，所有标签以实际终止结果为准，不以控制器名字决定。

数据先按 episode 索引取模分成 80% 训练和 20% 验证，再做任何采样。BC 使用训练集中的成功规则示范、现有 `make_bc_agent`/`BCAgent.update` 和 `MemoryEfficientReplayBuffer`，保留零动作及完整轨迹边界。验证报告包含训练前后动作 MSE，以及不参与数据采集的 20 个独立 seed rollout；不要求把训练完成写成策略成功率达标。

奖励分类器复用仓库 `create_classifier`，使用双视角图像，正样本为实际满足硬成功定义的终止帧；负样本含接近成功的边界帧。训练正负各半采样，验证保持独立 episode 的真实采样比例，固定阈值 0.5，输出混淆矩阵、precision、recall、准确率和误报/漏报图像。样本数要求训练正样本至少 200、负样本至少 1000；不足时检查数据生成，不重复同一终态凑数。

## 归档与检查

小体积报告位于 `docs/reports/stage3/review-*/`，大体积产物位于 `docs/reports/stage3/runs/<同名目录>/`，后者由 Git 忽略。必须一并传递 runs 才能在另一台机器读取数据和 checkpoint。

- `result.json`：源码 SHA-256、阶段起止 UTC/elapsed、训练统计和全部产物 SHA-256。
- `wall-clock.jsonl`：阶段命令、开始/结束时间、实际耗时；阶段 stdout/stderr 分别保留在 log。
- `bc-wall-clock.jsonl`、`classifier-wall-clock.jsonl`：实际更新步数、loss、单调时钟和 checkpoint 恢复事件。
- `bc-checkpoints/`、`bc-final/`、`classifier-checkpoints/`：保存模型和优化器，逐叶验证磁盘恢复一致。
- `files.sha256`：仓库相对路径校验清单，可在根目录执行 `sha256sum -c <报告目录>/files.sha256`。

本阶段验证刚性、固定场景下的接口和离线训练流程。尚不覆盖柔性线束、真实机器人控制、相机标定、材质与光照泛化、硬件安全或 sim-to-real 成功率。BC 权重不自动迁移到 SAC。

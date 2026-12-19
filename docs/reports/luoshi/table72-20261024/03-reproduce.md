# 桌面母口复现与真人接管入口

在仓库根目录、Python 3.10 的 `hilserl` 环境运行。已完成的本次结果见 [总报告](README.md)。输出目录必须是新目录，避免覆盖保留的 checkpoint；下列 `table72-repeat` 是另一次实验示例。

```bash
conda activate hilserl
export OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python scripts/fetch_luoshi_assets.py
python scripts/verify_luoshi_table72.py --output runs/luoshi_mujoco/table72-repeat-physics
python scripts/luoshi_mujoco.py collect --task table72 \
  --output runs/luoshi_mujoco/table72-repeat/dataset --episodes 60
python scripts/luoshi_mujoco.py bc --task table72 \
  --dataset runs/luoshi_mujoco/table72-repeat/dataset \
  --output runs/luoshi_mujoco/table72-repeat/bc --steps 2000 --batch-size 64
```

`collect --episodes 60` 生成 60 train、10 validation、10 test，共 80 回合。重训后从新 `bc/report.json` 读取 `best_checkpoint`，不要假定一定是 step 1600。以下使用**本次已保留**的最优 BC，执行新的纠正采集与训练：

```bash
python scripts/luoshi_mujoco.py hil --task table72 \
  --dataset runs/luoshi_mujoco/table72-20261024/dataset \
  --checkpoint runs/luoshi_mujoco/table72-20261024/bc/checkpoints/step_00001600 \
  --output runs/luoshi_mujoco/table72-repeat/hil \
  --steps 400 --episodes 20 --batch-size 64 --collection-spread 2
python scripts/luoshi_mujoco.py evaluate --task table72 \
  --checkpoint runs/luoshi_mujoco/table72-20261024/hil-final/checkpoints/step_00000400 \
  --output runs/luoshi_mujoco/table72-repeat/restored-eval --episodes 5 --seed 7000
```

SAC 恢复训练需同时指定原有 replay 源和 `--resume`，目标步数大于恢复步数；`--initialize-sac` 用于从上轮 SAC 保留优化器、重新采集新训练 seeds，不与 `--resume` 同时使用。两个入口都会检查物理/任务/BC/数据身份。固定测试 seeds 4000–4019、6000–6009 不可用于 HIL 训练。

## 真人仿真接管（待操作员实际采集）

需要桌面显示和真人操作。此入口只访问 MuJoCo 与指定鼠标，不控制机械臂。本次未执行设备采集，`human` 数据数量仍为 0。

```bash
python scripts/luoshi_mujoco.py teleop --task table72 \
  --checkpoint runs/luoshi_mujoco/table72-20261024/hil-final/checkpoints/step_00000400 \
  --output runs/luoshi_mujoco/table72-human-session01 \
  --episodes 10 --seed 8000 --spacemouse
```

从 human 模式开始，鼠标回中松键后 `p` 交给策略；`t` 或鼠标使能键接管；`q` 结束并保存当前回合。桌面任务禁用右臂切换，右臂保持。当前仿真入口使用鼠标按钮索引 0 使能、1 停止；实机默认恰好相反，现场必须核对映射。屏幕视角决定仿真输入坐标，不能把仿真手感当成实机坐标验收。

没有 `--checkpoint` 时采集纯真人示教；没有 `--spacemouse` 时支持键盘 WASD/EC 平移、IK/JL/UO 旋转。原始序列的 `sources` 明确记录 policy/human；有策略时另写纠正子集。操作员中止保留截断标记，不会变成成功。

真人接管完成后，可用新数据继续训练（目标步数 500，沿用原 SAC 优化器）：

```bash
python scripts/luoshi_mujoco.py hil --task table72 \
  --dataset runs/luoshi_mujoco/table72-20261024/dataset \
  --checkpoint runs/luoshi_mujoco/table72-20261024/bc/checkpoints/step_00001600 \
  --initialize-sac runs/luoshi_mujoco/table72-20261024/hil-final/checkpoints/step_00000400 \
  --replay-source runs/luoshi_mujoco/table72-human-session01 \
  --output runs/luoshi_mujoco/table72-human-trained01 --steps 500
```

需先抽查真实执行动作、终局、来源与纠正前后图像；训练报告根据归档实际来源填写 `human_participated`，不会把真人 replay 固定标成 scripted_expert。

## 回放与产物索引

```bash
python scripts/replay_luoshi_mujoco.py \
  --replay runs/luoshi_mujoco/table72-20261024/hil-final/replay \
  --episode online-5000 --output runs/luoshi_mujoco/table72-repeat/takeover.mp4
python scripts/report_luoshi_table72.py --root runs/luoshi_mujoco/table72-20261024
```

回放会验证每步状态、reward、终局与截断，并生成 MP4、末帧 PNG 和核验 JSON。报告脚本从已完成实验读取指标，生成两张图与 checkpoint 哈希索引。

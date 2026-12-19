# 珞石双臂 MuJoCo：2026-10-24 阶段验收

**历史版本提示：本页属于桌面分置构型，代码固定在 `1bfe7f3`。收到实机照片后已切换中央立柱构型，下面的训练数字不代表新构型效果。当前入口见[总目录](../../../luoshi-work-index.md)和[立柱构型检查](../pedestal-20261024/README.md)。旧数据和 checkpoint 原样保留；复现旧版本需使用对应 commit 的独立 checkout。**

四个阶段均已完成候选模型上的实现、检查和报告。当前可以进行真实 MuJoCo 的数据生成、三路视觉 BC、BC→SAC、仿真专家接管、分 buffer 保存、继续训练及纯策略评估。**模型与现场的对应关系、夹爪物理标定和真人/实机操作未验收。**

| 阶段 | 结果 | 证据 |
|---|---|---|
| 1 官方模型导入 | 14 关节、16 网格；FK/Jacobian、惯量/限位、静止与运动检查通过 | [模型报告](01-model.md) |
| 2 双臂场景 | 官方臂网格、近似固定 AG-165-90、桌面与 3 路实际 RGB；截图/视频通过 | [场景报告](02-scene.md) |
| 3 控制与插入 | 12D 动作，500 Hz 物理/20 Hz 策略；专家 20/20；碰壁反例、超时 bootstrap 通过 | [任务报告](03-task.md) |
| 4 数据/训练/回环 | 80 条示教；BC 2,000 更新；两轮接管共 30 回合；SAC 至 500 更新 | [数据与 BC](04-data-bc.md)、[闭环与评估](05-hil-training.md) |

固定种子纯策略评估：常规扰动 BC/SAC 都是 19/20；2 倍扰动 BC 4/10，SAC 第一轮 5/10、第二轮 6/10。困难分布仍有失败，小样本变化不代表统计显著提升。

## 直接查看

- [双臂实际渲染](../../../../runs/luoshi_mujoco/20261024/scene.png)
- [SAC 成功 rollout](../../../../runs/luoshi_mujoco/20261024/sac-rollout.mp4)
- [策略 → 仿真专家接管 → 成功](../../../../runs/luoshi_mujoco/20261024/hil-takeover.mp4)
- [训练曲线与成功率](../../../../runs/luoshi_mujoco/20261024/training-results.png)
- [接管时动作/几何曲线](../../../../runs/luoshi_mujoco/20261024/takeover-trace.png)
- [BC 超时失败视频](../../../../runs/luoshi_mujoco/20261024/bc/evaluation/rollout-4000.mp4)

视频通过执行动作重新积分校验，状态最大误差 0；不是只播放关节位置，也不是生成式图片。大文件位于忽略的 `runs/`，不随 Git 分发。

最终 checkpoint 在独立进程、相同 47 个归档观测上输出动作完全一致。重新渲染后同一种子仍成功，但结束时间为 42 步（原 47 步）；初始右腕图像有 3 个颜色通道相差 1 灰度。闭环对微小视觉差异敏感，当前不承诺跨进程逐帧一致，详见阶段 4B 的恢复检查。

## 复现

在仓库根目录、Python 3.10 `hilserl` 环境运行。已有环境已具备 MuJoCo 3.3.7 / JAX；不需要 ROS、SDK、夹爪或相机硬件。模型缓存由官方 pinned commit 下载。以下每次训练输出目录必须是新目录，避免覆盖历史结果。

```bash
conda activate hilserl
export PYTHONPATH="$PWD/serl_robot_infra${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OPENBLAS_NUM_THREADS=1
python scripts/fetch_luoshi_assets.py
python scripts/verify_luoshi_mujoco.py --stage all

python scripts/luoshi_mujoco.py collect \
  --output runs/luoshi_mujoco/new/dataset --episodes 60
python scripts/luoshi_mujoco.py bc \
  --dataset runs/luoshi_mujoco/new/dataset \
  --output runs/luoshi_mujoco/new/bc --steps 2000 --batch-size 64
```

在 BC `report.json` 读取 `best_checkpoint`，传给 HIL 的 `--checkpoint`。本次实际选择的是 step 1900：

```bash
python scripts/luoshi_mujoco.py hil \
  --dataset runs/luoshi_mujoco/20261024/dataset \
  --checkpoint runs/luoshi_mujoco/20261024/bc/checkpoints/step_00001900 \
  --output runs/luoshi_mujoco/new/hil --episodes 20 --steps 400

python scripts/luoshi_mujoco.py evaluate \
  --checkpoint runs/luoshi_mujoco/20261024/hil-cycle2/checkpoints/step_00000500 \
  --output runs/luoshi_mujoco/new/evaluation --seed 8000 --episodes 20
```

精确继续训练：`hil --resume <SAC checkpoint> --replay-source <原 replay>`，数据及 BC 身份必须一致，`--steps` 指累计更新数。用新在线数据继续闭环：`hil --initialize-sac <SAC checkpoint> --seed 5200 --episodes 10 --steps 500`，保留 SAC optimizer、重新初始化新数据采样 RNG；父 checkpoint 的路径/哈希写进报告。`--checkpoint` 仍需指向固定 BC teacher。

CLI 会在运行前检查模型文件哈希；数据/checkpoint 还绑定模型、控制器、任务源码哈希及 MuJoCo 版本。修改物理环境后旧数据会被拒绝，需新目录重建数据并训练。模型变化不能靠修改 manifest 伪装兼容。

## 人工仿真入口

需要有桌面显示的终端。纯键盘不访问任何 HID；加 `--spacemouse` 才打开 3D 鼠标。该入口只能创建仿真环境，没有实机后端选项。

```bash
# 人工示教：保存到 demonstrations/。
python scripts/luoshi_mujoco.py teleop \
  --output runs/luoshi_mujoco/manual-demo --seed 7000 --episodes 3

# 策略 + 人工接管：buffer/ 保存全序列，demo_buffer/ 保存人工段。
python scripts/luoshi_mujoco.py teleop --spacemouse \
  --checkpoint runs/luoshi_mujoco/20261024/hil-cycle2/checkpoints/step_00000500 \
  --output runs/luoshi_mujoco/manual-hil --seed 7100 --episodes 3
```

键位：`1/2` 回中切换左右臂，`t` 接管双臂，`p` 回中交还策略，空格保持，`q` 截断并退出。鼠标沿场景相机坐标操作，两条臂方向一致；屏幕右/上/朝观察者对应平移三轴，按使能键才移动。键盘 `WASD/EC` 平移，`IK/JL/UO` 旋转。每回合重置为人工保持，必须显式交还策略。源标签区分 human / scripted_expert / policy；按钮回中/过期输入门控复用既有 `Takeover`。成功由仿真几何驻留判定，不支持按键强行标成功。

本次没有打开实体鼠标、没有真人完成操作验收；入口与数据截断/来源/存储逻辑经过软件检查。显示刷新受设备性能影响，不保证实时 20 Hz；训练时间以仿真物理时间为准。`KeyboardInterrupt`/输入 RuntimeError 会提交已完成的有效前缀为 truncated（mask=1）；进程强杀时未完成回合不保证保留，已提交回合不受影响。实机数据管线仍使用原有更严格的服务/时序/日志流程。

## 回归检查与下一步

147 项测试通过，覆盖珞石既有 driver/backend/gripper/数据/启动器、新仿真、FR3 物理环境、6D BC→SAC 和归一化兼容性。测试均为仿真或设备桩，没有真实机器人 I/O。首次从 stdin 启动 unittest 的 multiprocessing 子进程无法导入主文件；改用带 main guard 的脚本后完整通过，失败日志保留。另有 compileall、git diff --check、资产校验、视频逐动作回放检查。

最优先的下一步是获得现场 **W4C1C5 的 URDF/CAD/惯量、双臂安装外参和 TCP、AG-165-90 指尖与负载参数**，核对当前候选模型，再拓展初始位姿、摩擦/间隙/相机随机化和真实接管数据。当前只验收预持短程插入；抓取、夹爪开合动力学、独立拔出任务、实机自动打标分类器和 sim-to-real 均不在已完成结论中。

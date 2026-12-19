# P2 共用策略契约与 MuJoCo 任务验收

2026-09-20，P2 通过。交付范围为 **MuJoCo 仿真环境搭建完成**、版本化策略接口及 FR3 离线转换；未执行 P3 数据集采集、BC/SAC 训练闭环、人工 HIL 或真机控制。环境沿用 P0 Python 3.10 与 P1 MuJoCo 3.3.7，未增加依赖。

## 实现

- `NubelaXSim-v0` / `nubelax_sim` 实验：L1 随机 reset、稀疏成功奖励、连续保持判定、失败与超时、一次性脚本接管、实际接纳动作、时间戳和相机标定元数据。
- `fr3-preheld-v1`：基坐标六维动作（2 mm / 0.02 rad，20 Hz）；19 维 TCP 状态；两路 RGB 128×128。显式切片与共享坐标变换避免隐式 flatten 或旧 wrapper 改写语义。旧 Mock 保留 BGR。
- `fr3_preheld`：无设备副作用的 spec-only，以及构造 FR3 packet 的离线转换。力从 K 坐标旋转到基坐标，再按力臂平移到 TCP；测量速度也平移到 TCP。`O_dP_EE` 是约定的归一化 packet 字段，不声称 libfranka 原生提供该测量字段；未来驱动需提供实测速度。详见[接口说明](../../../../serl_robot_infra/nubelax_sim/README.md)。
- `fr3-cylinder-l1-v1` / `sim-fr3-camera-v1`：冻结候选工具、工装、控制器、任务阈值和相机配置。腕部相机外参随工具运动；归档标定记录 reset 时刻外参，固定安装关系由配置给出。

成功需深度 ≥15 mm、横向误差 ≤0.2 mm、倾角 ≤1°，连续保持 0.2 s，且无力/边界/穿透违规。过力、越界、无进展卡滞或非法几何终止失败；200 步超时截断，`masks = 1 - terminated`。零动作和回撤不会触发卡滞。基础设施异常抛错并要求 reset。

## 验收结果

| 检查 | 结果与证据 |
| --- | --- |
| 共用契约 | 11/11，含字段/单位、非单位姿态、左右乘、旋转工装限幅、力臂、RGB、接管和 spec-only 无设备/网络加载；[日志](contract-tests.log) |
| 任务及物理边界 | 12/12，含持续成功、近失、穿透、过力优先、卡滞、超时 bootstrap、状态复制、故障锁定；[日志](task-tests.log) |
| L1 随机初态 | seed 0～19，20/20 成功；2198 个策略 transition、109340 个物理子步；[报告](physics-report.json) |
| SAC 构建入口 | 两种 backend 均经 `make_sac_pixel_agent` 在 RTX PRO 5000 上构建并输出有限、范围内的动作；[报告](contract-report.json) |
| 反例 | 悬空、浅插、孔外均超时且 reward=0；穿墙故障注入为 invalid_geometry；过力为 force_limit；卡滞为 stagnation；无伪成功 |
| 渲染与资源 | EGL 双视角、实际 GLFW 窗口 5.13 s / 84 步、关闭与重建三次通过；[窗口记录](window.json) |
| 回归 | [P1 8/8](p1-regression.log)、[旧 Mock 19/19](mock-regression.log) |
| 静态/依赖 | 受影响 Python 文件 compileall、pip check、git diff --check 通过 |

20 个成功使用可访问真实几何的自动专家，不能当作视觉策略性能或训练完成。最终插入深度约 15.57 mm，保持时间均达到 0.2 s。成功轨迹居中时接触力为零，接触阻挡由独立反例及 P1 验证。

穿墙反例临时关闭孔壁碰撞，专门检验几何防伪成功；结束后恢复配置，不计正常物理表现。10 N 是逐子步终止阈值，**不是接触力硬上限**：强撞反例峰值约 54.12 N 后终止，不能据此推导实机安全限力能力。当前参数仅用于仿真。

相同 seed 的物理状态与随机参数完全一致；GPU 图像复验最大差 0 LSB。此前单测观察到极少像素有 1 LSB 差，重复渲染检查允许 ≤1 LSB；颜色转换 fixture 仍要求精确匹配。窗口测试没有人类按键，不能计为 P6 人工接管。

## 图像及归档

| 腕部近景 | 固定全局视角 |
| --- | --- |
| ![wrist 1](wrist_1-end.png) | ![wrist 2](wrist_2-end.png) |

已检查两视角终态。近景在插入时存在工具/孔座遮挡，后续视觉学习与真机相机适配需继续评估，布局改变应生成新版本。

完整产物保存在 `runs/p2/physics-final/`：双视角 `l1-seed0.mp4`（20 fps，仿真原速）、reset/end PNG、`rollouts.npz`、生成的 MJCF、配置、[相机标定](camera_calibration.json)及文件哈希。NPZ 是状态/动作验收轨迹，不是带完整图像的 P3 示范数据集。

`source-snapshot.tar.gz` 保存相关源码、测试、配置、依赖锁和固定模型资产；[source-manifest.json](source-manifest.json) 保存文件哈希及归档哈希。基线 HEAD 为 `2554c1a12000243f74dd4ddbb89894bee6b0ba5e`，实现尚未提交。其他用户修改保留。

## 复现

仓库根目录，激活 P0 的 `hilserl` 环境；所有 run-dir 必须新建：

```bash
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python scripts/fetch_sim_assets.py
python scripts/verify_policy_contract.py \
  --schema configs/fr3_preheld/policy_schema.json \
  --fixtures tests/fixtures/fr3_policy_contract.json \
  --run-dir runs/p2/new-contract --check-policy
python scripts/verify_sim.py --phase p2 --steps 1000 --episodes 20 \
  --run-dir runs/p2/new-physics
python -m unittest discover -s tests -p test_insertion_task.py -v
python scripts/preview_sim.py --phase p2 --seconds 60
```

`verify_sim.py` 默认 phase 为 p2；复跑 P1 请显式加 `--phase p1`。窗口预览仍为逐按键小步检查工具，没有 P6 的按住/松键/失焦处理。FR3 在线 transport 尚未实现；真实硬件版本、TCP、力零点、图像布局与现场停止响应留待 P8 实测。

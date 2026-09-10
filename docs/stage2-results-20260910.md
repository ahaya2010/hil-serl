# 第 3～5 天阶段报告：Mock 接口与 Actor/Learner 联调

日期：2026-09-10（UTC）。对应 [执行计划](plan-0909-2.md) 第 3～5 天，承接用户对第一阶段的审查确认。本阶段完成 SSH 无界面的 Mock 适配及真实学习进程联调，交付后停在第二次审查节点。

**审查补充：** 下文数字保留为首次验收的历史记录。审查发现交付缺少 Git 快照，且外置产物目录原为 `0700`，可能阻碍跨账户访问。整改与本次复跑结果以 [审查回应](stage2-review-response-20260910.md) 为准；原始产物的仓库内副本位于 [reports/stage2/runs/original-20260910/](reports/stage2/runs/original-20260910/)，逐文件校验见 [original-files.sha256](reports/stage2/original-files.sha256)。第 6～9 天仍等待复核。

**结论：本阶段 Mock 软件链路验收通过。** Actor 1000 步、18 项协议及异常测试通过；Learner 完成 10 轮更新并保存 checkpoint。结果证明软件链路可运行，不代表策略收敛、物理插孔成功或真机安全验收。

## 1. 完成内容

| 任务 | 结果 |
| --- | --- |
| 可独立替换的环境入口 | 新增 `NubelaXRobotEnv`、`nubelax_mock` 实验映射；规格构造不访问硬件或 HTTP |
| MockRobotServer | 独立 HTTP 进程，状态机、增量运动、工作空间和旋转限制、命令序号与 deadline |
| 故障与恢复 | 超时、HTTP 503、真实 socket 断开、损坏图像、急停、超力、看门狗；恢复需要显式 reset |
| 真实训练入口 | 直接运行 `examples/train_rlpd.py` 的 Actor/Learner，使用既有 SAC、ResNet10、agentlace 和 replay buffer |
| 纠正与数据记录 | 合成纠正进入在线和示范队列，记录实际执行动作、policy 接收版本、episode JSONL 和数据分块 |
| 无界面兼容修复 | RAM 键盘模块延迟导入；Franka 规格构造跳过 `/getstate`；RAM/USB 规格路径不加载奖励模型 |
| 训练脚本边界 | 修复 `truncated` 处理、空 checkpoint 目录和 BC 缺失/空数据判断；补齐上传确认、退出清理和异常数据保存 |
| 交付材料 | [开发指南](stage2-mock-guide.md)、[集成脚本](../scripts/verify_stage2.py)、[协议测试](../tests/test_stage2.py)、原始报告和持久化运行产物 |

沿用 `/opt/conda/envs/hilserl` 和原锁定依赖。本阶段仅重新注册本地 editable robot 包以发现新增模块；没有安装 MuJoCo、ROS、桌面环境或修改 GPU 驱动。已有 `AGENTS.md`、初步计划和第一阶段报告均保留。

## 2. 1000 步整链验收

成功运行窗口：`2026-09-10 02:06:25～02:08:11 UTC`，约 106 秒（包括造数据、进程启动、JAX 编译和训练）。这是功能检查耗时，不是吞吐基准。

| 检查 | 实测结果 |
| --- | --- |
| 合成示范 | 20 个成功 episode，共 380 条 transition |
| Actor | 执行并保存 1000 条 transition，在线最后 ID=999 |
| Learner | 10 轮，每轮一次 critic-only 和一次联合更新，共 20 次 `agent.update` 调用 |
| 参数下发 | Actor 接收 6 次广播（包括初始参数）；episode 日志记录本地接收版本 |
| 合成纠正 | 每 10 步一次，共 100 条，示范队列最后 ID=99 |
| Replay 容量占用 | 在线 1025 槽、示范 600 槽；槽数含用于保存首帧的辅助条目，不等于 transition 数量 |
| 时间上限 | 25 个轨迹边界，`dones=True`、`masks=1.0` |
| 纠正图像关联 | 200 次采样的 observation/next_observation 与原始纠正数据一致 |
| 审计日志 | 1000 个 step 事件，含原始动作、执行动作与纠正标记 |
| 模型产物 | `checkpoint_5` 和最终 `checkpoint_9`；序号使用从 0 开始的更新轮次 |
| 数值检查 | 最终训练指标有限；critic loss=0.367420，actor loss=-0.350867；不据此判断任务性能 |

机器可读结果：[stage2-integration-20260910.json](reports/stage2-integration-20260910.json)。训练 batch=4、双路图像 `(1,128,128,3)`、state `(1,19)`、动作 6 维，运行在服务器 GPU 上；验收未启用 W&B 上传。

持久化产物约 396 MB，位置为仓库旁的目录：

```text
/mnt/training-model/algorithm/zhichao.wang/workspace/hilserl-stage2-artifacts/hilserl-stage2-abzl9pec/
  actor.log / learner.log / mock.log
  synthetic_demos.pkl
  episodes/<uuid>.jsonl
  checkpoints/actor_summary.json
  checkpoints/learner_summary.json
  checkpoints/buffer/transitions_<step>.pkl
  checkpoints/demo_buffer/transitions_<step>.pkl
  checkpoints/checkpoint_5/
  checkpoints/checkpoint_9/
```

大体积数据和模型未放入 Git 工作树。完整日志随上述目录保留；成功验收运行没有 Actor/Learner Python 异常退出。

## 3. 异常测试与回归

[协议测试日志](reports/stage2-unit-20260910.log)：**18/18 通过，16.405 秒**。测试覆盖：

- 1000 步越幅输入与随机旋转，实际动作和工作空间保持有界；确定性 reset 与观测结构正确。
- 时间上限和成功结束、合成纠正覆盖动作、NaN/Inf/错误维度输入拒绝、重复序号拒绝。
- HTTP 延迟超过客户端超时后，迟到命令不再执行；HTTP 503 后必须 reset 才能恢复。
- 关闭并重新启动 HTTP socket 服务后恢复；损坏 PNG 导致暂停和客户端故障锁存。
- 急停必须显式清除，超力不移动，看门狗暂停并清零速度。
- Episode JSONL 内容、空 checkpoint 数据目录、异常退出数据保存与 bootstrap 语义。
- RAM、USB、Mock 三种环境规格的无硬件构造。
- Agentlace 独立服务器重启：首次 4 条、重复确认不重复插入，断线检测后保留队列补传 8 条，末 ID=7。

第一阶段 GPU/BC/SAC/分类器回归检查：**9/9 通过**，运行窗口 `02:10:05～02:11:07 UTC`。93 个源码文件语法解析、依赖一致性、核心导入、GPU/JIT、replay 契约、权重、BC/SAC 更新及 checkpoint 恢复、奖励分类器更新均通过。证据：[回归 JSON](reports/stage2-baseline-regression-20260910.json)、[回归日志](reports/stage2-baseline-regression-20260910.log)。

交付检查：`git diff --check` 通过；editable 安装生成的 egg-info 元数据变化已清理。测试进程和 Mock/Actor/Learner 均已退出，没有保留后台训练或服务进程。

## 4. 联调中修正的问题

| 发现 | 修正与验证 |
| --- | --- |
| 第一次策略 JIT 超过 2 s 看门狗，首动作被拒绝 | 将推理预热移到 reset 前；保留原超时保护，重新跑完整链路通过 |
| 非连续纠正直接进入节省内存的图像 buffer，会关联错误首帧 | 每条纠正标记独立存储片段，masks 不变；实际回放抽样校验通过 |
| `agentlace.update()` 忽略部分队列上传失败 | 逐 store 获取服务端 ID 并确认上传，失败停止 Actor；独立服务重启测试通过 |
| 时间上限只作为 info，未结束轨迹 | Actor、示范录制和 BC 评估统一处理 `truncated`；25 个时间截断正确落盘 |
| 已存在但为空的 checkpoint 目录触发输入/索引错误 | 仅发现实际 checkpoint 时恢复；空数据目录返回起始步 -1；集成从空目录启动 |
| 部分退出路径残留 socket 或丢失未刷写的数据 | finally 关闭环境和通信资源，异常保存分块并标记片段结束；自动测试与整链退出通过 |
| 姿态分量裁剪可能扩大反算出的实际动作 | 触及旋转边界时保持原姿态；随机旋转与越幅输入检查通过 |

## 5. 已知边界与下一阶段

本阶段是同主机软件协议验收。两路合成图像目前相同，没有深度、接触力学、真实传感延迟和标定。Mock 看门狗按请求触发检查，不能作为实时硬件保护；所有动作尺度、阈值和安全状态都需真机重新审核。RAM/USB 只验证规格构造，没有执行真机任务。

上传恢复保证限于仍保存在进程内队列的数据；没有实现持久化 exactly-once、长时断线自动续训或模型/数据的分布式原子快照。Actor 在 episode 上传失败时停止并保存；服务启动等待沿用依赖行为，一键验收由外层超时管理。SIGKILL、掉电或磁盘故障仍可能丢失最后一个未保存分块。详细契约见 [开发指南](stage2-mock-guide.md)。

**待你审查后进入第 6～9 天**：MuJoCo/EGL 无头最小插孔环境、观测动作契约复用、离线录制/回放、BC 与奖励分类器训练。无需你在 SSH 客户端准备桌面仿真环境；下一阶段将先验证服务器 EGL 和离屏渲染。真机型号、笛卡尔控制 API、相机和力传感器信息可在进入真机适配前补充。

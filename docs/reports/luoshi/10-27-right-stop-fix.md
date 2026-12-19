# 右臂录制 8 步后停止：排障与修复

日期：2026-10-27。操作入口见 [采集说明第 11 节](../../1027-luoshi-right-collection.md#11-按-s-后动一点就停--worker-requested-stop)。所有修改均在 `xcore` 外。

## 事实与仍未知项

- 原回合：[right-live-demo-20261027-203625](../../../runs/luoshi_hil/right-live-demo-20261027-203625/)。已实际启动 RT，并有 8 条真人动作/状态/图像 transition；约 0.45 秒后停止。
- SDK 最后记录 `stopMove`、`exec stopLoop`；机器人子进程停在 native 等待，未到写 `robot/report.json` 的位置。父进程以通用 stop 事件掩盖了异常，并掩盖了清理超时。不能把旧报告中的 null 当作“没有运动”。
- 最初触发原因没有写盘。只读进程内存诊断被系统权限拒绝，未绕过权限；现场确认停止和下使能后才终止该旧子进程，父进程自行退出。没有操作用户原有暂停的 SpaceMouse 会话。
- 0.25 rad/s 关节速度阈值来自慢速诊断流程，与用户要求沿用的 100 mm/s、20°/s 遥操不一致。8 条有效样本最大关节速度 0.182212 rad/s，最后输入增大，可能在下一帧越界；这不是确诊触发证据。其他候选包括实时回调、跟踪或输入/反馈检查。
- 只读 [实机状态复查](../../../runs/luoshi_hil/right-stop-fix-20261027/observe-after-onsite-stop/report.json) 为 `PowerState.off`；inspect 同时要求 idle 和静止，连接正常释放。此次没有运动复测。

## 修改及影响

1. `luoshi_right_hil.py` 新增独立故障/阶段 Pipe。SDK 即使卡住并持有 Python GIL，进入 native 调用前的消息也已发给父进程；父进程把触发时最后反馈、命令、目标、数值指标和回调错误写入 `robot-lifecycle.json`。
2. `VelocityPlayer` 发布回调已生成结束帧的事件；`ProbeRobot.close` 等待该事件，先停运动和确认下使能，再进入 `stopLoop`。在确认下使能后先保存完整反馈和命令，避免它们再次被 `stopLoop` 阻塞在内存里。事件不是控制器 ACK，native 清理仍可能失败，必须看最终确认字段。
3. 独占机器人锁改由机器人子进程持有，清理卡住时仍阻止新的本入口控制会话。清理未确认明确保留在 error 中，包含 PID，不自动强杀实机控制子进程。
4. 新遥操入口移除复制来的 0.25 rad/s 额外停止阈值，保留全部位置/跟踪/时序检查及控制器保护；关节速度仍保存。原有限程 action-chunk 诊断自己的关节阈值保留。行为改动记录在每条新 session 的 `runtime_guards` 中，动作速度和数据契约不变。

## 检查结果

产物总目录：[right-stop-fix-20261027/10-27-排障产物总目录.md](../../../runs/luoshi_hil/right-stop-fix-20261027/10-27-排障产物总目录.md)。

| 检查 | 结果 / 证据 |
|---|---|
| 故障先于 native 卡顿送达；机器人锁仍独占；结束帧/下使能在 stopLoop 前 | 4 项，`shutdown-tests.log`；fake SDK 的 `PyDLL.usleep` 持有 GIL 模拟阻塞，没有硬件连接 |
| 急停拒绝与启动字段 | 4 项，`startup-tests.log` |
| 与原 SpaceMouse 逐帧速度数学一致 | 5 项，`speed_parity-tests.log` |
| 原动作 chunk 及错误退出 | 10 项，`action_chunk_probe-tests.log` |
| 接管仲裁、回执、三 buffer 与异常截断 | 16 项，`right_pipeline-tests.log` |
| 相机落盘、因果时间对齐 | 8 项，`right_capture-tests.log` |
| 合成 online 完整回合 | 50 条，接管段 1/2 共 20 条，`synthetic-verification/verification.json`；真实 HIL-SERL replay 重读一致 |
| 原失败回合已提交数据 | 8 条、18 个引用相机帧逐值核验，`failed-episode-audit.json`；缺失触发帧和完整 SDK 反馈，未宣称全回合验收 |
| 实机只读状态 | off / idle / 静止；`observe-after-onsite-stop/report.json` |

测试首次运行的 `tests.log` 保留了两项测试夹具/启动方式错误：stdin runner 不支持 spawn 重载入口，假 SDK 的读方法遗漏 `ec=0`。改用模块入口、补齐假 SDK 错误码后，以上六份独立日志共 47 项通过。这不是重复实机尝试记录。

## 下一步

现场使用原 demo 命令启动新目录：先保持、少量移动、回中、按 `x` 验证完整清理；确认 `power_off_confirmed=true`、`robot_cleanup_confirmed=true` 且返回 shell 后，再采正式 `y` 成功 demo。随后用 online 依次 `p → t → p → t → p → y/f` 验证真人接管分段和存储。当前 policy 仍是保持占位输出，学习策略 rollout 未接入。

新退出顺序的真实 SDK 行为和连续真人运动尚未复测，不将离线检查写成实机已打通。

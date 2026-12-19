# online实时运动错误与J5限位排查

> 2026-10-29重装切换：本页保留原阶段的记录、参数与结论；J5换臂形及夹爪/D405重装后，当前采用独立insertion-v4，操作以[公共入口](10-27-插接公共入口.md)和[实习生交接](10-29-插拔任务实习生交接.md)为准。不要复制本页旧数据路径或旧checkpoint到当前实机。

2026-10-29；回合 `online-bc-20261029-115159`。本次检查保存文件，并在设备锁下只读查询控制器状态、限位、历史日志和运动事件；未启动运动、复位报警或更改限位/控制参数。

## 判断与证据

本次命令和checkpoint加载成功，实际使用visual-history8-consistent-seed42的step_00002000，状态输入no-dq、双图、8帧历史。SDK在11:52:47.063记录 `Exception in do_loop, exit`，worker随后读到hasMotionError并退出。故障发生在human接管期间，不是路径、模型契约或模型加载错误。

**强证据指向第5轴到达已启用的软限位上限。** 不是因为末端看起来还有移动空间，就能保证各关节仍有空间。

| 项目 | 读数 |
|---|---:|
| J5软限位（事后只读查询） | -178° ～ +178°，已启用 |
| 故障前最后反馈J5 | 177.994652° |
| 距上限剩余 | 0.005348° |
| 最后反馈J5速度 | +0.008378 rad/s，仍朝上限方向 |
| 停机后只读查询J5 | 178.000845° |

控制过程（命令序号从0开始）：初始保持0–13，人工14–53，policy54–310，人工接管311–593。policy段J5从166.92°到171.48°，段内最大173.64°；最后人工段从171.48°升至177.99465°。这不表示policy已具备可靠自主能力，只说明本次停止时控制权及实际关节变化。

当前程序仅返回hasMotionError布尔状态；查询到的运动事件没有具体错误码。历史日志存在J5范围错误50101，但时间为09:13及更早，**不能当成本次11:52故障码**。因此结论基于本次实际轨迹与读回限位，未宣称获得了本次精确控制器报警码。控制器日志时钟与主机存在偏差，也不能直接按两个时间字符串混同事件。

本次最大回调间隔12.979ms，小于公共回调20ms保护阈值；没有触发此前另一回合的 `RT callback gap; no catch-up`。这不等于网络和调度绝对无抖动，也不把另一回合的超时当成本次根因。最后1秒目标与实测位置距离最大约0.476mm。

## 数据和退出

完整verify通过：593条transition，主buffer新增593、demo新增0、接管新增282；1188个被引用相机原图帧、命令/反馈/图像、时间因果关系及真实HIL-SERL replay回读通过。回放593帧。原始outcome仍为aborted，不能因为verify通过而改为成功。

底层提交594条命令，最后序号593未形成完整transition；记录只提交有完整观测和动作证据的593步，不补造末尾一步。

退出记录的stop_move、power_off、stop_loop、idle_stationary、stop_receive、disconnect全部通过；后续只读查询也返回PowerState.off、OperationState.idle。`Finished callback was not observed within 0.5 s`发生在SDK停止回调后的清理等待阶段，本次native teardown仍完成；它不是已确认的首发故障原因。

## 下一次操作

命令路径无需修改。先由现场操作者在RobotAssist/示教器核对J5和各轴当前位置、限位及工具接触状态，按现场恢复流程在手动模式将关节回到正常工作区，再确认新的起始姿态对完整插入、拔出过程都留有关节运动空间。不要在当前J5已到上限的姿态直接重复同方向笛卡尔动作或重跑模型；不要取消/放宽限位，也不要用r后退宏当作关节解限工具。接触插口时需同时评估工具约束，不能盲目点动。

如果故障仍复现，保留新回合及故障当时示教器报警码，继续对照各轴轨迹和限位；仅凭通用hasMotionError不能将所有后续故障都归为J5。本次没有自动执行恢复动作，也没有修改速度、方向、阈值或xcore。

## 证据

- [原始回合报告](../runs/luoshi_hil/insertion-v3/online-bc-20261029-115159/report.json)
- [轨迹分段与最后命令](../runs/luoshi_hil/insertion-v3/setup/rt-fault-20261029-115159/trajectory-diagnosis.json)
- [只读限位、关节位置、事件和历史告警](../runs/luoshi_hil/insertion-v3/setup/rt-fault-20261029-115159/controller-limits-event-readonly.json)
- [只读状态和历史日志](../runs/luoshi_hil/insertion-v3/setup/rt-fault-20261029-115159/controller-log-readonly.json)
- [完整核验报告](../runs/luoshi_hil/insertion-v3/setup/rt-fault-20261029-115159/verify/report.json) · [回放视频](../runs/luoshi_hil/insertion-v3/setup/rt-fault-20261029-115159/verify/replay.mp4)

[公共入口](10-27-插接公共入口.md) · [工作总目录](luoshi-work-index.md)

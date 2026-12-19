# P6 键盘接管工程验证与 USB 插拔演示

2026-09-24：**P6 工程实现与自动验收通过；按用户要求，真人验收稍后进行。** 自动输入注入不是真人操作，尚无至少 20 段真人接管证据，因此不将 P6 标为完整通过。P7 尚未开始。本次未连接真实机器人。

## 已实现与实测

| 项目 | 证据 |
| --- | --- |
| 原生 MuJoCo/GLFW 窗口 | 全景与孔口近景、接管模式、段数、接触力和终止状态 |
| 接管输入 | Shift + WASD/RF、IK/JL/UO；窗口内 press/release/focus 回调，无全局 hook |
| 无输入与松键 | 无输入、Shift 单独、反向按键抵消均不产生纠正；松键恢复策略 |
| 失焦与暂停 | 清空所有按键并暂停；失焦等待期间 simulation time 保持 1.2499999999999731 s；重新聚焦仍暂停 |
| 暂停复位/退出 | 自动生命周期测试在 80 条暂停复位、150 条 Esc；实际保存 150 条 / 11 次外层 / state.step 22，两个进程退出码均为 0 |
| 正式自动接管链路 | 240 条 MuJoCo transition，24 个 synthetic 段，72 条纠正，168 条自主动作 |
| 学习与同步 | 原 RLPD 两进程，20 次外层 / state.step 40；实际应用版本 0、8，更新覆盖 31.90 s |
| 接管动作双 buffer | learner 内逐条核对 72/72 条纠正在 online 与 demo 的动作、奖励、mask、前后状态和双路图像 |
| 视频与输入 | 240 帧视频全部解码；逐帧对应 transition 与 command event、segment ID |
| 回归 | 43 项键盘、USB 接触、在线恢复契约、策略契约、插入规则与物理环境测试通过；compileall、Shell 语法、diff 空白检查通过 |
| P5 脚本模式回归 | 新运行 120 条 / 8 次外层 / state.step 16；正常提交退出及全量 replay/图像审计通过 |

主运行：`runs/p6/keyboard-engineering-002/`；生命周期运行：`runs/p6/keyboard-lifecycle-001/`。原始输入、replay、checkpoint、视频保存在 ignored `runs/`，本目录保留小型 JSON 和日志。首轮 `keyboard-engineering-001` 也通过，但主报告采用增加逐条实际 buffer 核对后的 002。

关键证据：[输入/动作/视频审计](keyboard-audit.json)、[实际双 buffer 核对](keyboard-buffer-audit.json)、[在线审计](online-audit.json)、[生命周期事件](lifecycle-events.jsonl)、[43 项测试日志](regression-tests.log)、[P5 回归](p5-regression-audit.json)。

这些数据证明接管链路，不证明 SAC 学会插入。主运行 4 次物理过力终止、2 次检查点截断，未出现物理成功。峰值 56.02 N；10 N 是每 1 ms 子步检测的终止阈值，不是接触峰值硬限幅。全部失败保留，与 P5 语义一致。

## 数据、暂停与退出语义

键盘覆盖命令与策略命令经过同一个动作限幅及物理控制器。实际执行动作同时写入 online 与 demo，未接管时只写 online。`audit.input_source` 和事件中的 `synthetic` 明确区分自动验收与窗口真人输入；自动验收调用同一覆盖接口，不冒充人类示范。

键盘模式每条 replay 记录以 `dones=True` 隔离前后帧，避免任意时刻复位/退出造成跨 episode 拼帧；物理终止与 checkpoint boundary 独立记录，`masks` 仍保留正确的 bootstrap 语义。代价是每条 transition 约占两个图像 slot。暂停时不调用物理 `step`，继续发送心跳并接受参数；Esc 不需要额外移动，直接确认上传、保存尾部、等待 learner commit 后退出。强制杀进程仍只能恢复最后持久化 commit。

## USB 窗口演示

新增独立 `configs/sim_usb_demo.json` 和 `scripts/demo_usb_sim.py`，没有更改冻结圆柱任务。简化 USB-A 插头与矩形孔座使用实体接触几何；机器人执行对准、接近、插入、保持、拔出、移开。初次 reset 后所有运动由六维动作、笛卡尔阻抗和七关节力矩驱动，循环之间无传送或 IK 写入。

- 完整无头与窗口运行均完成插入 **8.987 mm**、拔出净空 **34.979 mm**，641 个 20 Hz 动作，约 32 秒仿真时间。
- 对准轨迹在预留间隙内通过，峰值接触力为 0 N；另有 4 mm 横向错位碰壁测试，确认真实接触阻挡、不能穿入到演示的 9 mm 深度。
- 完整窗口视频：`runs/p6/usb-window-001/usb-demo-h264.mp4`（641 帧解码检查通过）；原始视频、完整轨迹、运行配置和结果位于同目录。`usb-window-002` 是调整近景相机后供用户继续观看的窗口，暂停状态不算新一轮完成证据。
- 演示采用几何脚本，不是 SAC/BC 的 USB 泛化结果；模型是机械外形/碰撞包络，不含电气连通、内部弹片、锁止和柔性线缆。

![MuJoCo FR3 USB 插入的全景与近景](usb-preview.png)

## 真人验收的剩余步骤

在键盘训练窗口中按 Space 继续，按住 Shift 与运动键接管，松开后恢复策略。跨回合完成至少 20 段，操作暂停/失焦/继续，然后 Esc 保存退出。每个新回合会暂停，需重新按 Space。启动与审计命令见 [使用说明](../../../simulation-training.md#p6键盘接管与-usb-演示)。

仅当 `audit_sim_online.py` 通过，且 `audit_sim_keyboard.py --require-human` 核对不少于 20 段真实窗口操作后，才将 P6 更新为完整通过。`runs/p6/human-session-001/` 在用户确认延后真人验收后已停止并清理两个进程，没有计入真人证据。稍后启动请使用新的 run 目录。

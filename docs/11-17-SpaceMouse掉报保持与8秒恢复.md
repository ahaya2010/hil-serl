# SpaceMouse 掉报保持与 8 秒恢复

2026-11-17，经现场用户确认，公共采集和 rollout 改为“250 ms 后停止旧动作，保持期间等待最多 8 秒，必须收到新的回中数据才能继续”。本次未连接或移动机器人。

## 现场怎么操作

退出旧采集进程并等待正常清理，再运行原来的命令即可，不需要新增参数：

```bash
cd /home/operator/Workspace/vla/hil-serl
# 专家示教
bash scripts/collect_luoshi_v5.sh
# 或者：BC rollout（两者不要同时运行）
bash scripts/rollout_luoshi_v5_bc.sh
```

1. 正常遥操的速度、方向、死区及倍率不变。
2. 非零鼠标输入超过 250 ms 没有新轴数据，实时回调停止继续积分旧动作，保持最后的指令目标。终端显示“鼠标掉报：已保持位置……”。这不是再执行旧动作 8 秒。
3. 从进入保持的时间点起，最多等待 8 秒。请松开鼠标回中；只有实际收到新的回中轴数据才能恢复，继续推着鼠标发送非零数据不会解锁，也不会延长等待期限。
4. 恢复提示出现后继续遥操；若要交还策略，重新按 `p`。等待期间的 `p/t/r/选臂`不会执行，策略不会自动恢复。原人工接管内发生掉报不会凭空增加一次接管。
5. 8 秒内未完成恢复，回合按异常中止、保存并退出设备，不会自动复位或开始下一条。新的原因是 `SpaceMouse recovery expired: no fresh neutral within 8 seconds`。

`y/f/x/q` 的结束功能、任务总时长、相机时效检查仍生效；机器人反馈/父进程心跳/命令生产超时仍按原来的 250 ms 保护，实时回调间隔保护也未放宽。因此不是所有异常都能继续等待 8 秒。

## 数据与训练

- 短暂掉报恢复后，可以继续同一回合，再由现场按 y/f 结束。
- 等待段记录为 `source=hold`、零动作，并标记 `input_recovery_hold`。
- 如果 250 ms 边界发生在两个记录步之间，RT 会保留原请求动作，在对应回执加 `input_recovery_interrupted`，不把“部分执行后被停止”的动作伪称为完整执行；导出时该步同样标为掉报段。
- 原始回合、完整 replay 保留这些段。成功 demo 的 demo_buffer 也保留完整时间序列，避免破坏历史帧连续性。BC/SAC 训练先构建历史，再跳过带标记的动作；Actor–Learner 接收回合时同样过滤。接管 buffer 不收掉报保持/被中断的动作。
- 标记不是成功奖励，不修改终局 y/f；已有数据和 checkpoint 的图像/状态/动作契约不变。旧数据没有该标记，读取行为不变。

## 实现位置

- `serl_robot_infra/luoshi_env/input_recovery.py`：独立恢复状态，`RECOVERY_WAIT_S = 8.0`；不修改共用的 `INPUT_TIMEOUT`。
- `workers.py`：HID 掉报事件、实际回中时间和 RT 恢复状态发布。
- `cartesian_control.py`、`retreat.py`：上层保持/回中恢复，RT 独立停止旧动作；阻止等待期间切回策略或启动后退。
- `session.py`：记录恢复配置及运行源码摘要。
- `episodes.py`、`model_inputs.py`、`learning.py`、`sac_data.py`、`actor_learner.py`：保持标记、buffer 路由和训练采样过滤。

没有改动 `xcore/` 文件。单独运行原来的 `xcore/example/spacemouse_cartesian_rt.py` 仍沿用它自己的超时行为；这里的新逻辑作用于公共采集/rollout。

## 检查记录

检查包含真实时间戳边界的纯逻辑测试、RT 回调测试，以及不连接硬件的模拟采集：非零掉报 → hold → 新回中数据 → 恢复 → y 保存成功；同时验证 replay 和 8 帧历史读取。回归覆盖原有遥操速度、倍率、复位、任务指标、SAC 数据和 Actor–Learner。

最终检查：102项测试通过，13个改动Python文件语法检查通过。

检查日志：[tests.log](../runs/luoshi_hil/insertion-v5/experiments/input-recovery-20261117/tests.log)。最终结果见同目录 `report.json`。本次未做新的真机掉报恢复试验；无线设备掉报的根因仍未确定，这次改动是恢复处理，不代表已修复无线链路。

# BC 实机 rollout 结束后独立复位

> 11-19更新：本文原单轮和10cm描述为历史行为。当前shell入口已连续运行，复位为3cm后返回固定XYZ/朝向，见[最新入口](11-19-BC连续rollout入口.md)。

> 11-19更新：下文10cm为当时行为；当前独立自动复位改为后退5cm，再恢复示教水平朝向。普通r键只退5cm。见[当前复位说明](11-19-复位五厘米与水平姿态.md)。

> 11-17后续更新：本页旧实验路径保留作历史记录；新demo/online统一写v5/replay，新online放v5根目录。当前命令和SAC离线结果见[统一入口说明](11-17-v5人工标注SAC诊断与统一数据池.md)。

**11-17 14:39日志核对：** 成功后的4次独立复位均正常完成；`unlabelled`不是失败。当前4条任务中止来自人工接管时SpaceMouse输入超过250ms未更新，不是自动开始下一条rollout。[原因、证据与无机器人检测](11-17-BC接管鼠标超时与复位结果说明.md)。


2026-11-17。用户确认：沿当前法兰−Z后退10cm；y成功后自动复位，f/x后等待人工确认。采用已有示教采集的AutomaticRetreat与r动作，控制速度、坐标系、负载及现有保护不变，不修改xcore文件。

## 现场命令

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/rollout_luoshi_v5_bc.sh
```

本次检查时快捷脚本已配置为**5500 checkpoint**、`bc-history1-step5500-trials`；保留该选择。6000仍是先前验证总MSE最低的模型，旧两条练习也使用6000；不要把不同模型的数据合并统计。运行时会打印本次模型和保存路径。

- `s`准备、回中`p`运行；c/i和人工接管规则不变。
- **y**：结束成功任务、停止设备、提交buffer并完成原图无损压缩，随后重新连接设备，在鼠标回中后自动执行独立后退10cm。落盘/压缩/准备设备需要时间，不会在按y瞬间直接后退。
- **f/x**：回合正常保存且设备退出后，终端提示`r`确认后退、`q`跳过并退出。此处r只是确认回合外复位，不是将动作追加到已经结束的任务。若已通过其他入口手动复位，请q跳过，避免再次后退。
- **q、Ctrl+C、超时、采集/写盘/压缩/设备退出异常**：不自动复位。保留诊断后停止，必要时使用已有独立reset入口。
- 后退开始前等待鼠标回中；后退运动中任意键或推动鼠标中止，取消/异常不会自动重试。
- 实测后退到位并停稳后，本次脚本退出。下一条需重新运行命令，仍由你按s、p开始，不自动启动policy。

“复位”是相对当前位置沿当前法兰−Z后退10cm，不返回保存的关节姿态，不自动对齐下一条初始位，也不开合夹爪。成功后若需不同初始扰动，可在下一次首次p前人工准备。

## 公共 record 接口

新增可选参数：

```text
--reset-after-trial --reset-seconds 15
```

`--reset-seconds`是复位进入RECORDING后的时限，不是后退持续运动15秒；到位并停稳便结束。省略`--reset-after-trial`时仍保持原来的“结束即退出，不自动复位”行为。仅支持单臂、insertion_only、online checkpoint、人工y/f/x结果；不用于demo或视觉奖励自动结束流程。

快捷脚本已带这两个参数。自己拼接完整record命令时，也要加这两个参数才有此功能。

## 数据与指标隔离

以默认5500组为例：

```text
insertion-v5/bc-history1-step5500-trials/
  online-时间/                 任务图像、episode、report、trial-metrics
    post-trial-reset.json      是否确认、是否完成、复位路径和结果
  replay/                      仅任务回合
  resets/reset-online-时间/    独立复位的图像、动作、实际反馈和report
```

任务y/f/x标签、奖励、c/i标记、Cycle Time与成功率不会因之后的复位改变。即使任务成功但复位失败，原回合依然保留成功；脚本返回非零并在`post-trial-reset.json`标记`reset_incomplete`，不能只凭shell退出码否定已保存的成功任务。

复位采用hold入口触发既有r动作，显式清除checkpoint、视觉奖励、evaluation及buffers；不写demo/intervention/replay，不生成trial-metrics，因此汇总不会把复位算成新尝试。复位期间仍独立保存诊断图像和反馈，并非不记录任何信息。

自动复位日志没有伪装成此前的人工`failure-recovery.json`计时。若要沿用[评测说明](11-17-v5单帧BC与实机指标评测.md)中的人工恢复计时器，应在f/x后选q跳过这次自动流程，再按原独立复位/计时步骤操作。两种方式不要重复执行。

## 实现与验证

- `luoshi_env/continuous_collection.py`提取`make_reset_args`、`reset_completed`，示教连续采集和rollout共用同一复位配置及到位检查。
- 新增`luoshi_env/rollout_reset.py`：一条任务最多跟随一次复位；只有正常成功y自动后退，f/x须r确认，其余情况停止。
- `scripts/luoshi_session.py record`新增可选接口；快捷脚本默认开启。
- 新增7项测试，覆盖y自动、f/x确认/跳过、q/超时、写盘/退出失败、取消不重试、配置校验及完整synthetic任务→复位。
- synthetic端到端检查：任务50条transition，随后独立后退10cm并实测完成；主任务report/metrics字节不变；仅1个task commit；reset不导出buffer、不生成评测回合。
- 既有连续采集7项、session8项、trial metrics6项回归；共28项测试。全部为模拟/离线检查，本次没有连接或移动真实机械臂。

检查日志与源码哈希保存于本次`insertion-v5/experiments/rollout-reset-validation-*`目录，见工作总目录索引。首次真机使用后可查看`post-trial-reset.json`与对应reset的`report.json`确认现场完成。

本次检查归档：[report.json](../runs/luoshi_hil/insertion-v5/experiments/rollout-reset-validation-20261117-140228/report.json)，同目录保存4组测试日志。

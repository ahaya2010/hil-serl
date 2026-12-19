# rollout 接入 Learner 参数发布

日期：2026-11-25（Asia/Singapore）。已完成代码接入及无硬件测试。本次没有启动机器人或训练任务。用户已确认下一步采用 Critic20k 共享编码器/Q网络＋BC1000动作头启动在线 Learner。

最新补充：在线Learner现默认每50步后等待10条新入库成功/失败回合，见[节奏控制记录](11-25-SAC每50步等待10条新回合.md)。

## 使用方式

仍使用 `scripts/rollout_luoshi_v5_bc.sh`。不传 Learner 路径时，保留原固定检查点、确定性评测模式。传入 `--learner-output` 时，进入在线模式，初始模型取自该目录的 `ready.json`，不使用脚本原先的固定模型；后续在内存中接收新权重，不重复修改 shell 文件或从磁盘重新加载全部模型。

在线 Learner 的 `scripts/luoshi_train_sac.py` 需启用 `--serve --watch-replay --publish-period 50`。50按 Learner 外层循环计数，CTA=2时两个相邻常规发布点之间有100次Critic和50次Actor更新。启动和正常退出也发布参数。`online_utd`保持此前默认0，未重新启用新增数据预算；有限更新预算用完后 Learner 仍会结束，并非无限持续训练。

下面的路径是占位，需要替换为实际正在运行且已生成 ready.json 的 Learner 输出目录：

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/rollout_luoshi_v5_bc.sh --learner-output /实际的在线Learner输出目录
```

也可设置 `LUOSHI_LEARNER_OUTPUT` 后运行同一脚本。在线采集默认 stochastic；显式追加 `--policy-sampling deterministic` 可进行确定性对照，但这会改变探索方式。没有自动选取旧目录或最新实验目录，避免把离线诊断模型误当成在线服务。

## 参数何时生效

- Learner每50个Learner step发布参数，消息包含权重哈希、累计优化器step和learner_step。
- 采集端在每轮打开设备之前查询最新参数并预热，随后仍等待用户按s、p。
- 回合内到达的消息只进入待应用缓存，不替换正在运动的策略；下一回合准备时取最新版本，允许跳过中间版本。
- 这是明确的回合边界切换，与上游收到回调立即替换的时机不同。50步发布不意味着每个发布版本都被真机执行，也不保证等待s/p期间继续刷新。
- 重连首次查询服务最新权重；如果服务不可用或没有有效参数，不开启下一回合。已经开始的回合不会因发布消息而改变策略。

## 数据及奖励

保留现有手动y/f/x、接管、评测计时和独立复位流程。passed、export_committed且outcome为success/failure的任务回合通知Learner；aborted及reset不发送。提交文件先写入持久outbox，成功发送后移入receipts。原始回合/标签不因消息发送而修改。

此入口使用手动y/f结束，故要求Learner启用watch-replay：Learner通过现有VisualReplayLoader做视觉奖励派生和审核，再决定是否入训练池。网络接收成功不等于已入训练池。每轮打印最近的Learner入库结果；可在Learner incoming目录检查拒绝原因。未绕过分类器验收、模型契约或回合校验，未将诊断元数据修改成验收通过。

## 记录与代码

- Learner：`published-policies.jsonl`逐次记录发布时间点的learner_step、optimizer step及权重哈希；`ready.json`包含publish_period、watch_replay和publication_unit。
- 采集端：`v5/actor-sync/<model_sha256>/actor-policy.json`记录最新应用版本；outbox/receipts保存传输记录。每条任务`report.json`的policy记录实际使用的版本和learner_step；`learner-transfer.json`记录该回合发送结果。
- 接入模块：`serl_robot_infra/luoshi_env/rollout_learner.py`。
- 生命周期：`rollout_reset.py`保留原连续及复位逻辑，在退出时关闭网络客户端。
- 通信复用：`actor_learner.py`；训练发布：`scripts/luoshi_train_sac.py`；命令行：`scripts/luoshi_session.py`及`rollout_luoshi_v5_bc.sh`。

## 验证

共23项测试通过：rollout learner接口4项、真实双进程Agentlace通信1项、模型复用及两条模拟连续回合6项、复位8项、训练默认值及网络更新4项。另通过shell语法、Python编译、CLI帮助检查。覆盖同进程模型复用、待应用参数不修改活动策略、回合边界更新、Learner step传输、未连接服务时拒绝下一回合、任务与复位数据区分、shell在线模式选择。

真机端到端尚未执行；下一步启动在线Learner前，已核验Critic20k的观测/动作契约与当前live配置一致，现有视觉奖励授权仍能以operator_accepted状态加载。Critic20k源仍标记diagnostic_only/deployable=false，不能把它直接冒充正式服务的ready.json；在线初始化需明确记录来自诊断预训练的来源，并保留源文件。

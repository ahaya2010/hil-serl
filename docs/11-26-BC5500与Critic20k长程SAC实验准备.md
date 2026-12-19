# BC5500 与 Critic20k 长程 SAC 实验准备

## 已确认

- 训练预算：新增 200,000 learner steps。
- 初始化：与 BC5500 兼容的 `critic-demo-fail-default-20261123/checkpoints/step_00020000`；其中 Actor 来源为 `bc-history1-20261117-095908/training/checkpoints/step_00005500`。
- batch_size：256；两池五五采样，每池 128 条 transition。
- 独立离线实验，不替换当前采集策略。
- 用户最终指定 Critic:Actor＝2:1，其余优化参数按当前仓库默认值。

## 入口准备

`scripts/diagnose_luoshi_sac_after_critic.py` 新增 `--batch-size`，历史默认仍为 16，本轮明确传入 `--batch-size 256 --updates 200000`。BC 参考样本分配也随 batch 调整。

该入口新增 `--cta-ratio`，本轮设为 2：每个 learner step 用两个独立的256样本batch，先只更新Critic，再更新Critic、Actor、Temperature。每个batch两池各128条。新增显式 learner_step/learner_steps 记录，避免把已有 Critic20k 算作本轮 learner steps。30k 以后每 10k 步保存与评估一次；保留初期密集评估。

## 最终配置与启动

采用前述固定67条成功demo＋100条失败，训练帧分别19,856和25,604；验证集与原实验保持一致，测试集不用于训练。尚未混入后续新增回合。

`--optimization-defaults current` 读取项目默认学习率常量与折扣：三类学习率均3e-4、γ=0.98、τ=0.005、目标熵−3、α从0.01自动调节。无预热、无BC正则、无终局保留采样、冻结ResNet；沿用父模型可学习标准差（初始0.05，上限5），不固定小方差。Critic TD目标依当前仓库不添加熵奖励，Actor仍包含熵项。

为保持已确认的 BC5500＋Critic20k 可加载，保留旧两层256与独立编码器结构，未换成后来的共享编码器/三层512。Q及target权重继承Critic20k，Actor均值继承其冻结的BC5500；优化器重新初始化，温度参数重置。启用严格优化器选择，Critic独立更新时不会推进Actor/温度Adam计数或残余动量。

本轮新增Critic400,000次、Actor/温度各200,000次；含预训练累计Critic420,000次，最终checkpoint目录名为`step_00420000`。TensorBoard横轴使用本轮learner steps 0–200,000。训练总采样102,400,000条transition（有放回），每池51,200,000条。与旧30k相比同时改变batch、学习率、γ和更新比，不能将结果差异全部归因于时长。

实验：`runs/luoshi_hil/insertion-v5/experiments/sac-200k-b256-cta2-bc5500-defaults-20261126-183731/`。

- `command.json`：完整启动命令；`run.py`：独立后台任务，训练结束自动生成图表。
- `train.log`：日志；`process-result.json`：退出结果（结束后生成）。
- `training/progress.json`、`training/evaluation.json`：进度与分段评估。
- `training/framewise/`：全3365验证帧的Online/Target Q差、Actor MSE/NLL。
- TensorBoard：http://127.0.0.1:6006/ ，自动发现本实验。

已验证：入口 `--help` 可用、Python语法通过、实际采样256条且两池各128条。4项训练默认/调度/优化器隔离测试通过。后台任务已于11月26日18:37（新加坡时间）启动，需以进度与退出报告判断训练完成，启动不代表200k已完成。

5项失败数据与冻结划分测试也通过。首次启动在零步历史输出比较处退出：8/9120个动作分量偏差超过1e-4，最大1.2277e-4，尚无训练更新。已核验两份检查点SHA256以及Critic20k中Actor编码器/MLP/均值头与BC5500逐值一致。初始化新增Actor/Q及target参数的精确不变校验；历史浮点输出容差改为5e-4，实际差异写入`initialization-audit.json`。保留首次启动文件于`startup-attempt-1*`，重新从同一初始化启动，未续用失败尝试中的状态。

重启后的初始化精确权重检查通过，历史Actor/Q输出最大差分别5.6595e-5 / 6.9022e-5。已完成真实第一步并保存`step_00020002`：直接读取序列化Adam计数，Critic=2、Actor=1、Temperature=1（初始化均为0），验证2:1调度及优化器重置生效。后续200k在独立进程中继续执行。

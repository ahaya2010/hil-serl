# TensorBoard 的 my_metrics / validation 曲线修复

时间：2026-11-25（Asia/Singapore）。问题来自日志桥接，不是模型在同一步往返训练。

## 原因

1. 旧桥接使用 `rglob` 返回的文件系统顺序导入检查点和逐帧评估，没有排序。TensorBoard依事件读取顺序连线，因此出现三角形、回折与不合理的平滑值。`validation` 和 `my_metrics` 都受影响。
2. 训练日志只识别单数 `learner_step`，遗漏部分实验的 `learner_steps`；检查点也遗漏 `update_counts.learner_steps`。联合训练的累计critic更新数20k–40k被错误当成本轮learner step，部分训练日志则落在step0。
3. 原实现将已经处理过的评估文件永久跳过；后来补算或修订的评估无法正确插入历史位置。

## 修复

`tensorboard_logs.py` 统一解析实际计数：优先顶层及 `update_counts` 中的learner步数；有明确CTA配置且缺少实际计数时，扣除预训练critic更新数再换算；critic-only与BC保留各自优化器更新数。不使用配置中计划训练预算作为当前步数。

首次导入、晚到评估、评估修订时重建受影响实验的TensorBoard派生日志，按step排序，同step同tag保留最新值。训练日志仍增量读取，半行等待写完。重建后重启TensorBoard展示服务以清除旧内存点；Learner、采集、原JSON日志和模型文件不受影响。后台展示服务短暂重启期间页面可能暂时断连，恢复后刷新即可。

旧派生日志保存在：
`runs/luoshi_hil/insertion-v5/tensorboard-archive/before-order-fix-20261125-201028/`。
新的事件仍写到原 `tensorboard/`，网址仍为 http://127.0.0.1:6006/ 。

## 核验

3项专项测试通过，覆盖乱序目录、较早评估晚到、源评估修订、重启无重复、训练半行、单/复数计数、预训练偏移及critic-only步数。

从正在运行的TensorBoard HTTP接口读取1792条 `validation` / `my_metrics` 标量曲线，全部横轴严格递增、没有重复step。审计文件：`runs/luoshi_hil/diagnostics/tensorboard-v5/order-audit.json`。

具体例子：

- `shared-joint-critic20k-bc1000-20261124` 的actor MSE横轴已由累计critic更新20k–40k修正为learner steps `0,250,500,1000,2000,5000,10000`，首末MSE为0.00264432、0.65446126。
- `sac-fixedstd0001-alpha001-paired-20261125/bc-mse10/training` 的验证方向错误率按 `0,250,500,750,1000` 顺序显示，数值为 `0.0530973,0.1858407,0.1769911,0.1504425,0.1504425`；不再以文件创建顺序回折连线。

TensorBoard的 `my_metrics` 是每个检查点在验证帧上的均值、范围、比例等汇总随训练步数变化；原来的逐帧Q差和动作误差图仍在实验的framewise报告中。不同实验（BC、critic-only、联合SAC）的step单位仍有区别，比较时应选同类型实验。首次查看建议刷新页面并将Smoothing设为0，直接核对原始点；平滑不改变底层数据。

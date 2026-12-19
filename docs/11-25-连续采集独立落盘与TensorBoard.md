# 连续采集独立落盘与 TensorBoard

创建：2026-11-25，Asia/Singapore。适用 v5 的 collect / rollout 连续入口。

## 改动目的与已有耗时证据

用户反馈自己的采集间隔明显长于同学使用的版本。本次不改变20 Hz动作步频率、遥操速度、策略速度缩放或相机分辨率，主要移除回合间串行保存等待，复用机械臂连接和使能状态。

11月25日现有真机日志中，以下成功回合的原始帧压缩耗时来自 `storage/compression-latest.json`：

| 回合 | 动作步数 | 原始帧数 | 原同步压缩耗时 |
|---|---:|---:|---:|
| online-20261125-150956-897082 | 373 | 609 | 15.075 s |
| online-20261125-151047-894036 | 375 | 612 | 12.001 s |
| online-20261125-151134-113371 | 312 | 516 | 10.025 s |

对应相机结束同步耗时约1.479、0.301、0.486秒。旧流程还会在任务、独立复位及下一条任务之间重复建立控制连接、上下使能。上述压缩耗时已足以解释一部分长等待；尚未获得同学机器的同口径日志，不能认定机器差异的全部原因。

新流程把这些重型写盘、同步、入池和压缩操作移到独立进程。后台压缩上一条时，采集侧可以复位、准备或采下一条。并非严格只有两个操作系统进程：原来的相机、鼠标、机器人工作进程保留，新增独立磁盘进程，分离控制与存储职责。

## 操作方式

正常退出正在运行的旧采集程序，再重新运行原命令即可生效；已运行的 Python 不会自动加载修改。

```bash
bash scripts/collect_luoshi_v5.sh
bash scripts/rollout_luoshi_v5_bc.sh
# 继续原有在线 Learner 模式：
bash scripts/rollout_luoshi_v5_bc.sh --start-learner
```

两入口默认启用 `--persistent-capture`。每条示教仍需重新按 **s**；rollout仍需 **s、p**。y立即结束任务记录，沿法兰−Z后退3厘米，再返回已确认的固定XYZ及朝向；复位独立记录，不进入训练buffer。f/x后保持静止，确认USB已拔出、返程无障碍后按r返回固定位置，q退出整批。没有自动替用户按s或p。

本版本跨回合保持机器人连接、使能及静止控制。等待s/r时不是下使能状态，也不释放设备锁，不能同时启动另一个遥操脚本。按q退出整批或发生异常时执行完整停止/下使能，再等待后台落盘完成。仍保留实时回调、反馈、活动控制心跳和鼠标过期保护；边界必须确认停稳才允许复位。磁盘进程失败或有限队列装满会中止采集，避免静默丢帧或无限积压。

需要恢复旧串行方式可显式使用：

```bash
bash scripts/collect_luoshi_v5.sh --no-persistent-capture
bash scripts/rollout_luoshi_v5_bc.sh --no-persistent-capture
```

相机当前仍在任务/复位段之间重新打开，保留原预览服务的设备租约交接；本次复用的是机器人生命周期和模型缓存。首次模型加载、相机准备、实际复位运动和停稳确认仍需要时间，不能保证回合间零等待。

## 落盘、入池、上传

`report.json` 最初显示 `persistence_status=pending`、`export_committed=false`，代表控制侧已交接，尚未承诺保存完成。磁盘进程收到该回合全部相机、机器人和动作日志结束屏障后，执行同步和完整episode提交，再发布replay commit。完成后报告变为 `durable`；压缩结束后 `persistence.json` 才是 `status=passed`。Learner通过既有watch-replay读取完整提交，不读取正在写入的半个回合。

队列最多96条写消息，最多4条等待最终处理的回合，防止内存无限增长。逐帧写入和最终压缩在磁盘进程内分开执行，可重叠；磁盘/CPU的总吞吐仍需跟上采集。退出请等待“后台落盘完成”，不要直接断电或杀磁盘子进程。

可选上传参数保持兼容：

```bash
bash scripts/collect_luoshi_v5.sh --upload-ssh
bash scripts/collect_luoshi_v5.sh --upload-ethernet
bash scripts/rollout_luoshi_v5_bc.sh --upload-ssh
bash scripts/rollout_luoshi_v5_bc.sh --upload-ethernet
```

省略则不上传，两参数互斥。只有成功任务回合完成落盘、入池、压缩，对于带复位报告的rollout还要求该报告不再处于进行中，才允许上传；独立复位不上传。具体连接配置与SHA-256校验见[已有上传说明](11-24-成功回合可选后台上传.md)。本次没有修改网络连接，也没有重新上传已有数据。

## 核验速度与诊断文件

新回合 `report.json → collection_timing`：

- `park_s`：请求停稳到获得边界报告所用秒数。
- `boundary_to_handoff_s`：结束处理开始到提交后台保存前的秒数，包含设备段收尾和小型元数据写入。
- `cutoff_to_handoff_s`：任务视频截止到交接前的秒数。

`persistence.json → timings`记录 `queue_wait_s`、`sync_s`、`export_s`、`compression_s`、`total_finalize_s`，这些属于后台耗时，不应再逐项累加到下一条开始前。queue_wait包含消息排队及等待其他生产者的结束屏障。可用相同长度短回合对比新旧流程，区分控制边界等待与后台工作量。

整批机器人SDK日志在 `collections/runtime-*/hardware/left/`，各回合自己的机器人/力矩记录仍独立保存。磁盘致命错误在 `collections/runtime-*/disk/writer-error.json`，回合最终处理错误在该回合 `persistence.json`。缺失或过期力矩仍不补零，当前模型输入不增加力矩。

## TensorBoard

本次已启动：**http://127.0.0.1:6006/** 。已验证29个历史/当前训练运行可读取，当前在线实验有114个标量标签。服务日志在 `runs/luoshi_hil/diagnostics/tensorboard-v5/service.log`。

后续启动：

```bash
bash scripts/tensorboard_luoshi_v5.sh
# 换端口：
bash scripts/tensorboard_luoshi_v5.sh --port 6007
# 仅转换现有日志，不启动服务：
bash scripts/tensorboard_luoshi_v5.sh --once
```

曲线乱序及计数口径已修复，见[11-25 TensorBoard修复记录](11-25-TensorBoard曲线顺序修复.md)。

每5秒增量读取 `experiments/**/metrics.jsonl`、checkpoint验证统计及已有逐帧评估汇总，输出到 v5 的 `tensorboard/`。不重新运行模型、不占GPU推理、不改变正在运行的Learner。恢复运行使用游标避免重复导入。

- `train/`：训练损失、温度及训练日志已有标量。
- `validation/`：保存检查点的验证统计。
- `my_metrics/`：已有逐帧报告的汇总指标，例如actor MSE；不会凭空补齐尚未评估的检查点。
- 有明确 `learner_step` 时横轴使用learner step；老格式仅有更新计数时保留更新计数，请勿跨不同实验误当相同单位。新导入历史曲线的Wall时间是导入时间，优先查看Step横轴。

本机TensorBoard依赖缺少 `pkg_resources`，已将setuptools80.9.0独立安装到 `~/.local/share/luoshi-tensorboard/deps`，仅启动脚本引用，没有升级训练环境的全局依赖。换机器需安装相应TensorBoard依赖；可用 `LUOSHI_TENSORBOARD_DEPS` 指定兼容依赖目录。

## 代码位置与验证

- `serl_robot_infra/luoshi_env/async_recording.py`：独立磁盘进程、异步journal、提交屏障、压缩/上传衔接。
- `persistent_capture.py`、`workers.py`：整批机器人生命周期、停稳/恢复与退出。
- `session.py`、`session_models.py`：采集和模型缓存接入。
- `continuous_collection.py`、`rollout_reset.py`：示教/rollout连续回合与独立复位。
- `tensorboard_logs.py`、`scripts/luoshi_tensorboard.py`：历史日志导入和实时桥接。

59项无硬件检查覆盖：同一机器人工作进程执行任务→3厘米后退及固定姿态复位→下一任务；仅任务产生replay提交；左臂力矩配对；后台压缩、回合durable状态；活动心跳超时仍停止；队列满不静默丢帧；上一条压缩阻塞时下一条原图仍可落盘；上传需同时满足保存和复位屏障；TensorBoard增量导入/重启/晚到评估。既有模型缓存、Learner、复位、连续采集、力矩、录制延迟测试也已复验。

截至本次交付，没有启动真机运动、没有中断原在线Learner。真实机器人跨回合保持控制的效果及提速幅度，仍需现场启动新版后用短回合确认，不能用模拟结果代替实机验收。

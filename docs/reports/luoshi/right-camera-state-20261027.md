# 实机 D405 / ZED Mini / 右臂状态联合采集

2026-10-27。总入口：[珞石工作总目录](../../luoshi-work-index.md)。产物：[right-capture-20261027](../../../runs/luoshi_hil/right-capture-20261027/)。

**已通过两轮各 15 秒的静态设备采集，最终一轮的全部原始图像已重新打开校验。** 本轮没有发送运动指令，没有设置使能、控制模式或负载；连接的是此前用户确认的 ZED 视角右臂，开始时控制器为 idle / power off。退出、设备释放通过。

**后续确认已解决安装侧问题：用户确认 D405 现装左臂，并明确授权将其作为右臂管线的腕部视觉输入。无需移相机即可继续验证采集、接管和 buffer。** 原始数据中的 `right_wrist` 是逻辑名，不代表实际安装侧；下方旧预览的“待核对”是生成时状态。新单臂入口已将 `physical_mount=left_arm` 写入数据契约，进展见 [单臂 HIL 管线报告](right-hil-pipeline-20261027.md)。静态记录仍不是示教数据；外参未标定不阻塞本轮数据管线验证。

![实际相机画面，D405 安装侧待核对](../../../runs/luoshi_hil/right-capture-20261027/verify-003/preview.png)

[15 秒实际采集视频（静态观测，非 policy rollout）](../../../runs/luoshi_hil/right-capture-20261027/verify-003/preview.mp4)。画面按记录的 20 Hz 观测顺序生成；左侧 D405，右侧 ZED Mini 左目校正图。

## 实现与数据含义

- [record_luoshi_right.py](../../../scripts/record_luoshi_right.py)：默认 `observe`，分别启动 D405、ZED、机器人反馈进程；20 Hz 汇总观测，保留 q / dq / 基座坐标 TCP。相机采集与无损写盘分线程，均不进入 1 ms 运动回调。
- [right_capture.py](../../../serl_robot_infra/luoshi_env/right_capture.py)：有界写盘队列、文件 fsync / 原子重命名、源时间单调检查、只选择观测截止时刻前已经存盘且父进程收到的样本。队列满或时钟倒退会明确失败。
- [verify_luoshi_right_capture.py](../../../scripts/verify_luoshi_right_capture.py)：离线重新打开全部 RGB / depth，核对内参维度、类型、序列号、元数据、观测引用与时序，生成 SHA256 清单和 H.264 视频。当前验收器只支持 `observe`。
- 在此前 [action chunk 入口](../../../scripts/luoshi_action_chunk_probe.py) 增加反馈与 chunk 记录回调，回调位于 Python 监控循环，位于 RT 控制回调之外。`record_luoshi_right.py --mode chunk` 可组合原先四段 5 cm 动作与相机记录，但**该联合运动模式本轮未在实机运行，不能标为已验收**。原动作入口的独立实机证据见 [上一阶段报告](right-action-chunk-20261027.md)。

相机原始数据为 RGB uint8；D405 另存与彩色对齐的 uint16 depth、深度尺度、原生 depth/color 内参及 SDK 外参；ZED 当前仅保存校正后的左目 RGB，没有开启深度。相机完整原始时间戳也保存，不跨设备直接相减。

汇总依赖**同一主机的 monotonic 接收时间**。`age_ms` 是主机收到数据至观测截止时刻的时间，既不是曝光延迟，也不是控制器内部状态年龄。约束为机器人接收年龄 ≤50 ms、相机接收年龄 ≤100 ms、两相机接收时间差 ≤50 ms；曝光同步未实现，机器人设备时间未由当前 SDK 读取器提供。

D405 使用真实设备帧号；ZED 的 sequence 是读取线程软件计数，只报告原生图像时间戳间隔，不用软件计数冒充硬件丢帧计数。第一轮代码尚未区分该标签，保留原记录并以第二轮修正版本为主要证据。

## 最终一轮检查结果

主记录：[observe-002](../../../runs/luoshi_hil/right-capture-20261027/observe-002/)，约 2.0 GiB，观测阶段 15.003 s。相机先行启动并在结束时排空写盘队列，因此原始相机帧数包含预热后的启动等待和退出阶段，不应直接除以 15 秒计算帧率。

| 项目 | 实测结果 |
|---|---|
| 20 Hz 观测 | **300 组**，0 次年龄/时间差拒绝，0 次相邻观测重复使用相机帧 |
| 原始帧 | D405 **543**，ZED **465**，机器人 **1,876** |
| 观测间隔 | p50 49.998 ms / p99 50.181 ms / 最大 50.316 ms |
| D405 接收年龄 | p95 **32.20 ms** / 最大 32.67 ms |
| ZED 接收年龄 | p95 **38.75 ms** / 最大 39.21 ms |
| 机器人接收年龄 | p95 **8.32 ms** / 最大 9.11 ms |
| 两相机接收时间差 | p95 **9.12 ms** / 最大 26.84 ms |
| D405 设备帧号缺口 | 0；原生时间戳最大间隔 33.358 ms |
| ZED 原生图像时间戳 | 最大间隔 33.865 ms，超过 50 ms 的间隔 0；硬件丢帧数未提供 |
| D405 非零深度像素占比 | 中位数约 **55.1%**，尚未针对插口 ROI 验收深度质量 |
| 写盘队列 | 两路观测到的队列峰值均 1 / 容量 16 |
| 离线数据审计 | 全部 **1,008 个原始 NPZ** 重新打开；300 组引用、时间因果性、元数据一致性均通过 |
| 原目录保护 | `xcore` 原有 **303 个文件哈希未变，无新增文件** |

离线 **18 项测试通过**：动作流 10 项（新增记录回调抛错后停止控制并保留证据），相机存盘/时间因果性 8 项。新源码通过 AST 编译前语法检查。上述测试均未实例化真实机器人。这里只验证了 15 秒短采集，尚未完成十分钟稳定性检查和运动时图像模糊/时序验收。

采集后的源码只另加了“相机安装侧未核实、夹爪存在性来自用户先前描述”的 session 标记；`observe-002/session.json` 保留真实采集时源码 hash，没有改写。最终验收及预览版本为 `verify-003`；早期 `verify-002` 的右腕文字标注被本报告取代，原证据未删除。

## 保存位置

| 内容 | 入口 |
|---|---|
| 第一轮 / 最终一轮 | [observe-001](../../../runs/luoshi_hil/right-capture-20261027/observe-001/) / [observe-002](../../../runs/luoshi_hil/right-capture-20261027/observe-002/) |
| 采集结果、源代码 hash、设备序列号 | [report.json](../../../runs/luoshi_hil/right-capture-20261027/observe-002/report.json) / [session.json](../../../runs/luoshi_hil/right-capture-20261027/observe-002/session.json) |
| 图像与每帧清单 | [right_wrist](../../../runs/luoshi_hil/right-capture-20261027/observe-002/right_wrist/) / [scene](../../../runs/luoshi_hil/right-capture-20261027/observe-002/scene/) |
| 实际状态 / 观测索引 | [robot/states.jsonl](../../../runs/luoshi_hil/right-capture-20261027/observe-002/robot/states.jsonl) / [observations.jsonl](../../../runs/luoshi_hil/right-capture-20261027/observe-002/observations.jsonl) |
| 独立数据审计 / 校验和 | [verification.json](../../../runs/luoshi_hil/right-capture-20261027/verify-003/verification.json) / [sha256.json](../../../runs/luoshi_hil/right-capture-20261027/verify-003/sha256.json) |
| 相机与写盘测试 / 动作流回归 | [offline-tests-final.log](../../../runs/luoshi_hil/right-capture-20261027/offline-tests-final.log) / [chunk-regression.log](../../../runs/luoshi_hil/right-capture-20261027/chunk-regression.log) |
| 原目录哈希复核 | [xcore-after.json](../../../runs/luoshi_hil/right-capture-20261027/xcore-after.json) |

没有夹爪状态填充值，没有人为补零 action，没有 reward / success / terminated / truncated；`training_eligible=false`。数据没有导入任何训练 buffer。本轮没有新增训练或 checkpoint。

## 复现命令

仓库根目录，先配置私有部署变量 `LUOSHI_CHUNK_HOST` / `LUOSHI_CHUNK_LOCAL_HOST`，使用此前确认的目标臂地址和本机网卡地址。机器人必须空闲，关闭其他控制会话；只读 SDK 会话断开可能影响共享控制连接，因此不要和 SpaceMouse 控制程序同时启动这个独立诊断器。默认模式不会使能机器人。脚本不修改 `xcore`，SDK 日志写入本次输出目录。

```bash
export LUOSHI_PYTHON=/home/operator/miniforge3/envs/hilserl/bin/python
export OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1

capture_dir="runs/luoshi_hil/right-capture-manual-$(date +%Y%m%d-%H%M%S)"
bash scripts/luoshi_python.sh -B scripts/record_luoshi_right.py \
  --mode observe --seconds 15 --output "$capture_dir"

# 完全离线：重新读文件，输出验证报告、截图、视频。输出目录必须是新目录。
bash scripts/luoshi_python.sh -B scripts/verify_luoshi_right_capture.py \
  --capture "$capture_dir" --output "${capture_dir}-verification"
```

两路设备唯一时自动发现；多台 D405 / ZED 时必须用 `--d405-serial` / `--zed-serial` 选定。选择序列号只确认设备，不能替代安装侧核对。当前无损存储约 2 GiB / 15 秒短采集，长采集前应准备磁盘预算；观测进程仅传元数据，不传图像大数组。

## 下一步优先级与验收条件

1. **已完成：确认视觉输入。** 当前左臂 D405 作为用户授权的管线视觉输入，保留实际安装侧与原始图像方向，不以改装/标定作为本轮前置条件。目标右臂型号实读为 `AR5-5_0.7R-W4C1C5`，继续使用已验证控制器笛卡尔接口。
2. **P0：统一遥操与记录的控制所有权。** 在 `xcore` 外新建集成入口，沿用用户已经调好的 SpaceMouse 方向、限速和初始位姿；同一机器人连接记录实际提交目标与实际反馈。不要另启一个只读连接去旁听正在运动的旧示例。先完成短空程的图像+action+状态联合验收，再做十分钟稳定性检查。
3. **P0：回合与接管边界。** 接入人工开始/结束、成功/失败/中止标签，保存 proposed / submitted / measured、action 来源、chunk/step 与策略版本。核对人工 demo、在线完整轨迹、接管 correction 分开落盘；时序错误或急停明确截断且不冒充成功。先验收 10 条完整回合及异常回合。
4. **P1：真实任务闭环。** 右臂夹爪、线缆、TCP/负载和握持完成实测后，采局部对准插入示教。新增右臂主动的任务契约，核对图像键、动作维度/单位/坐标和左右臂屏蔽；历史 `table_fixed_left` 为左臂主动，不能直接复用到本次任务。先人工终局标签，完成 buffer→learner 更新→actor 新权重→真人接管→继续运行的最小闭环。自动打标和更多训练在此基础上验证；本轮诊断记录不能充当示教。

以上第 2–4 项仍待集成或实机验收；此前仿真成绩和独立动作空程成功均不能替代这些检查。

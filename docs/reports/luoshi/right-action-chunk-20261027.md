# 右臂实机 action chunk 空程验收

2026-10-27。**已实际执行并通过**，使用用户确认的 ZED Mini 视角右臂；左臂没有建立 SDK 连接。用户已确认原控制会话退出、5 cm 路径无干涉且现场有人值守。沿用现有遥操脚本的世界方向：X 前、Y 左、Z 上；这不是新测得的 ZED 外参。

## 本次做了什么

新增入口：[scripts/luoshi_action_chunk_probe.py](../../../scripts/luoshi_action_chunk_probe.py)。不修改或导入执行 `xcore` 的原有示例，不调用回默认姿态、拖拽、夹爪、重力/负载标定程序。复用已调通的 `setControlLoopCar → startMove(cartesianPosition) → startLoop(False)` 接口及当前控制器 TCP；SDK 自行完成笛卡尔逆解。

轨迹为：**左移 50 mm → 右移 50 mm 回起点 → 上移 50 mm → 下移 50 mm 回起点**，姿态保持启动时姿态。它不是向起点两侧各偏移 50 mm 后再回中：总路径约 200 mm，相对起点的目标距离最大 50 mm。

- 首帧保持实际 TCP；初始保持 1 s，每段移动 5 s，段末保持 1 s，计划共 25 s。
- 动作点为 20 Hz，501 个 6D 点；每 chunk 10 点，共 51 个 chunk。生产端最多提前准备两个 chunk。
- 本次动作语义为“相对启动 TCP 的**绝对世界坐标平移偏移**，米；旋转向量恒零”。不是归一化增量，也不是关节角。未来模型必须显式适配这个接口，不能直接把另一种 action 数组接进来。
- 端点采用五次平滑曲线生成动作点，SDK 1 ms 回调线性插值；峰值规划速度约 18.75 mm/s。
- chunk 序号/时效/形状、跨 chunk 速度、缺包、20 ms 回调间隔、150 ms 生产/反馈超时、10 mm 跟踪误差、2° 姿态误差及实际关节速度均有检查。异常不追赶补发、不外推旧动作。
- 实时回调不查询设备、不写盘、不打印。结束时先停止运动/回调，再保存数据；退出确认下使能、idle 和关节静止。

接口参考：[官方 Python 方法](https://docs.rokae.com/docs/SDK--0-7-x-AR/python/python_method/)、[AR 实时控制说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/cpp/%E5%AE%9E%E6%97%B6%E6%A8%A1%E5%BC%8F%E5%B8%B8%E8%A7%81%E9%97%AE%E9%A2%98/cpp_rt_ar_special/)。

## 实机结果

| 项目 | 实测结果 |
|---|---|
| 控制器上报型号 | **AR5-5_0.7R-W4C1C5**，7 轴 |
| 控制器版本 | `3.2.1.C224.20260618` |
| 安装旋转 | SDK `baseFrame` 为 Rx = +90°，与右臂已验方向一致 |
| 当前 TCP | 法兰偏移为零，按右侧尚未装夹爪的实际配置执行，没有虚构夹爪偏移 |
| 实际运行时间 | **25.0497 s** |
| 左移端点 | 控制器反馈 Y 偏移 **49.9999 mm** |
| 上移端点 | 控制器反馈 Z 偏移 **50.0001 mm** |
| 两次回起点 | 都通过 <2 mm 且低关节速度的到位检查 |
| 最大跟踪误差 | **0.8161 mm**，包含启动瞬态 |
| 最大姿态偏差 | **0.08376°** |
| 动作 / 反馈 | **51 chunks / 3,125 帧实际反馈 / 25,001 次 RT 回调** |
| 最大回调间隔 | **2.309 ms**，未达到 20 ms 停机门限 |
| 反馈主机接收间隔 | p50 8.517 ms / p95 8.855 ms / p99 9.039 ms；SDK 配置为 8 ms |
| 退出状态 | 停止、下使能、idle 与静止检查通过；cleanup_errors 为空 |

上述位置/姿态来自控制器反馈，不是外部计量系统测量。末端静态误差的小数不代表实体安装达到微米级精度。实际机型后缀与早期仿真使用的 W4C4A2 不同；本次使用现场 SDK 求解，没有用旧仿真模型发关节命令。后续数据契约应记录这里读到的真实型号。

![指令与实际反馈](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/motion-trace.png)

## 产物与检查

总目录：[runs/luoshi_hil/right-chunk-20261027/](../../../runs/luoshi_hil/right-chunk-20261027/)。

| 内容 | 文件 |
|---|---|
| 只读检查与起点 | [observe-001/report.json](../../../runs/luoshi_hil/right-chunk-20261027/observe-001/report.json)、[execute-001/initial-state.json](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/initial-state.json) |
| 实机验收报告 | [execute-001/report.json](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/report.json) |
| 所有 chunk 与提交时间 | [chunks.json](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/chunks.json) |
| 实际 q/dq/TCP、回调目标、阶段与接收时间 | [feedback.json](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/feedback.json) |
| 原始动作点 | [planned-actions.npz](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/planned-actions.npz)、[plan.json](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/plan.json) |
| 文件哈希、动作对账和时间检查 | [verification.json](../../../runs/luoshi_hil/right-chunk-20261027/execute-001/verification.json) |
| 离线测试 | [9 项检查日志](../../../runs/luoshi_hil/right-chunk-20261027/offline-tests.log)、[测试源码](../../../tests/test_luoshi_action_chunk_probe.py) |
| 原目录保护 | [xcore-after.json](../../../runs/luoshi_hil/right-chunk-20261027/xcore-after.json)：原有 **303 个文件无修改，无新增文件** |

离线覆盖首帧、四段 50 mm 与回起点、右臂世界→基座映射、跨 chunk 连续性、重复/过期/非法动作、断供与回调超时。落盘后独立核对所有 chunk 拼接与计划逐值一致，反馈时间严格递增；SDK hash 与本次执行源码 hash 已保存。

## 使用入口与下一步

仓库根目录，Python 3.10 `hilserl` 环境；默认 `plan` 不连接任何设备。每次使用新输出目录，`-B` 避免向原 SDK 目录写入 Python 缓存。SDK 日志写到本次输出目录。机器人地址和本机地址通过部署环境变量提供，不写入源码。

```bash
python -B scripts/luoshi_action_chunk_probe.py --mode plan \
  --output runs/luoshi_hil/right-chunk-plan-new

# 在现场已确认目标机械臂、原控制程序退出及空间后，设置私有部署变量：
# LUOSHI_CHUNK_HOST、LUOSHI_CHUNK_LOCAL_HOST
python -B scripts/luoshi_action_chunk_probe.py --mode observe \
  --output runs/luoshi_hil/right-chunk-observe-new
python -B scripts/luoshi_action_chunk_probe.py --mode execute \
  --output runs/luoshi_hil/right-chunk-execute-new
```

本次完成的是 **模拟 policy 输出的实机动作通路 + 实际反馈记录**，没有加载训练模型，没有采集真人 demo，也没有启动 D405/ZED 图像流。这些记录是诊断轨迹，未导入训练 buffer。

下一步应接入右腕 D405 与 ZED Mini 的同步记录：固定右臂任务/动作坐标约定，按主机单调时钟关联图像、q/dq/TCP、动作 chunk 与实际执行时段，保留相机原始时间戳和丢帧信息；再把 SpaceMouse 人工段与 policy 段接到同一记录器，验证接管边界与 demo/online/correction 分开落盘。当前反馈时间是主机接收时间，尚不能声称相机与机器人已经同步。

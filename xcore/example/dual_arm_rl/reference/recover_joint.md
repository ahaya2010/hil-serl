# 双臂直接到目标：recover_joint_limits.py

该文件已改成基本 SDK 调用示例，保留历史文件名，**不再负责恢复关节超限**。左右句柄分别是 `left_robot`、`right_robot`，没有控制类或统一的 arms 对象。

## 修改目标和速度

全部在脚本顶部修改，无命令行参数、无 EXECUTE 开关：

```python
LEFT_IP = "ROKAE_HOST_UNSET"
RIGHT_IP = "ROKAE_HOST_UNSET"
LOCAL_IP = "ROKAE_HOST_UNSET"

LEFT_TARGET_RAD = [1.68, 0.76, -1.54, 1.52, 1.19, 0.73, 0.20]
RIGHT_TARGET_RAD = [-0.58, 1.02, -0.19, 1.15, -0.32, 0.42, -0.32]
LEFT_SPEED = RIGHT_SPEED = 0.1
```

- 目标为 J1～J7 的**绝对关节角，单位弧度（rad）**；直接传给 SDK，不再转换。`jointPos()` 读出的七轴 rad 可以直接填入。
- 保留你现在设置的左右目标数值与 10% 速度。两臂都回零时，把两组目标都设成七个零。这不是零点标定。
- `LEFT_SPEED`、`RIGHT_SPEED` 分别赋给 `MoveAbsJCommand.jointSpeed`：`0.01` 为 1%，`0.1` 为 10%。不是度/秒；实际时长由各臂位移、控制器限制和轨迹规划决定。
- `MOVE_TIMEOUT` 是等待到位的上限，不是指定运动时间。
- `TARGET_TOL_DEG=0.05` 仅表示到位误差容差为 0.05°，不影响运动目标的 rad 单位。

之前看起来回零，是因为脚本将弧度值误当成度再次调用 `math.radians()`。例如左臂 J1 的 `1.68 rad` 应为约 `96.26°`，却被下发成 `0.02932 rad`（1.68°）；2026-10-26 19:41 的 SDK `Process joints` 日志也记录了这个缩小后的目标。现在直接下发 `1.68 rad`。脚本会在连接前打印左右目标的 rad 与对应度数，并在到位后打印实际 rad 及最大误差，便于核对。下一次运行的目标将是修正后的较大角度。

## 运行

先退出其他运动、SpaceMouse、拖动程序，并确认当前位置和目标均合法、两臂运动路径无干涉。已有实际超限时，先通过现场恢复流程处理；这个简版不自动退回限位内。

```bash
/home/operator/miniconda3/envs/xcore/bin/python /home/operator/x.shu/workspace/robot/xcore/xcore/example/recover_joint.py
```

底部直接调用：

```python
if __name__ == "__main__":
    run()
```

运行即连接两臂、上使能并执行目标运动。两臂先各自缓存目标，再先后调用各自的 `moveStart()`，通常会并行运动；两次调用存在时间差，不保证严格同步起步或同时到达。

## 保留的 SDK 流程

1. `ArRobot()`、`connectToRobot()`：分别创建左右句柄并连接。
2. `setPowerState(False)` → 等待下使能 → `setMotionControlMode(NrtCommandMode)` → 等待 idle → `setOperateMode(automatic)`。
3. `clearServoAlarm()` → `setPowerState(True)` → 等待实际上使能。
4. `moveReset()` 清旧缓存；分别创建 `MoveAbsJCommand(target_rad, 100, 0)`，设置各自 `jointSpeed`。这里 `zone=0` 表示在目标停下。
5. `moveAppend()` 分别缓存目标；`moveStart()` 分别启动执行。
6. `jointPos()` 和 `operationState()` 等待两臂实际到位且 idle。
7. **正常完成时**：两臂 `setPowerState(False)`，确认后分别 `disconnectFromRobot()`。

仅保留 `check()` 检查 SDK 错误码和 `wait_state()` 等待状态两个辅助函数。基础 SDK 方法参见[官方说明](https://docs.rokae.com/docs/SDK--0-7-x-AR/python/python_method/)。

## 已删除的内容与使用边界

原来的限位查询/备份、临时关闭限位、逐轴 Jog 恢复、自动恢复限位及复杂异常清理均已移除。本脚本不调用 `setSoftLimit(False)`，也不会重设控制器的限位配置。

按本次要求，不保留 `try/finally` 异常或 Ctrl+C 自动清理。**报错、超时或 Ctrl+C 后，不能认为机器人已停止或已下使能**；一臂失败时，另一臂可能仍在执行已接收的轨迹，需要现场停止并确认状态。末尾的下使能和断开只在正常完成时执行。

本次仅做离线语法检查和模拟 SDK 测试，未连接实机。

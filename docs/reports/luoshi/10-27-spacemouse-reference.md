# 遥操运动按现有 SpaceMouse 脚本对齐

2026-10-27。用户要求以 `xcore/example/spacemouse_cartesian_rt.py` 为准，撤销新采集入口擅自添加的运动限制。原 `xcore` 文件未修改；没有启动实机运动复测。

## 修正内容

| 项目 | 当前行为 |
|---|---|
| 目标位移 / 旋转范围 | 直接读取原脚本；当前为 **1.3 m / 145°**，撤销采集入口的 5 cm / 10° |
| 实测位移 6 cm、跟踪误差 10 mm / 2°、关节速度阈值 | 当前遥操入口全部不再用于停止；实测指标继续记录 |
| 启动时额外的 2 mm / 0.5° 位姿漂移检查、固定安装角匹配检查 | 从遥操路径撤销；使用使能后的实际 TCP 作为起点，读取实际 baseFrame 和原脚本选中该臂的覆盖值。独立有限程 probe 保留自己的诊断检查 |
| 速度 / 方向 / 死区 | 读取原脚本：当前每轴 100 mm/s、20°/s，方向均 +1，死区 0.08 |
| 坐标与积分 | 读取 CONTROL_FRAME / DT，当前 world、1 ms；使用原脚本的归一化四元数增量和乘法顺序 |
| 滤波 / 输入超时 / 回调间隔 | 读取原脚本：当前 10 Hz、250 ms、20 ms |
| 控制精度 | 与原脚本一样使用 float64；原始指令回执保留精度，训练 action 在记录边界转为 float32 |
| 机械臂选择 | 继续由部署环境指定右臂。只解析原脚本的参数，不导入或执行脚本，也不采用它的默认机械臂地址 |

每回合保存 `session.json.teleop_reference`（实际参数及源文件 SHA256），`runtime_guards` 明确记录额外实测停止阈值为 null。启动时打印实际速度、范围、死区和周期，避免再次维护两套不一致的运动参数。

采集仍为 20 Hz 的仲裁、动作记录和相机/状态对齐；每条指令由 1 ms 回调积分。对照测试证明**相同采样输入下的运动数学与参考一致**，不声称两套程序的端到端 HID 采样延迟完全相同。接管 epoch、回执序号、图像/状态时效及数据存储检查继续执行；采集链断开或数据失效会结束回合。父进程、指令和反馈看门狗统一使用参考的 250 ms 输入时限，不作为额外运动范围限制。

## 检查与证据总目录

产物：[right-reference-parity-20261027](../../../runs/luoshi_hil/right-reference-parity-20261027/) · [验收汇总](../../../runs/luoshi_hil/right-reference-parity-20261027/verification-summary.json)。

| 检查 | 结果 / 文件 |
|---|---|
| 原控制数学逐帧对照 | 8 项通过：[speed_parity-tests-final.log](../../../runs/luoshi_hil/right-reference-parity-20261027/speed_parity-tests-final.log)。六轴正负方向、死区、多轴、20 Hz 更新、长距离及大角度；绝对误差阈值 5e-9 |
| 穿过旧范围、原参考边界 | 长平移越过 5 cm，长旋转越过 10°；在原脚本 1.3 m 和 145° 处，两者在相同回调停止；两秒多轴运动超过旧范围仍正常 |
| 启动不借用 probe 位姿阈值 | 2 项：[teleop_reference-tests-final.log](../../../runs/luoshi_hil/right-reference-parity-20261027/teleop_reference-tests-final.log)，假 SDK 验证新起点与滤波；原有限程诊断的独立检查仍生效 |
| 仲裁、记录与 buffer | 17 项：[right_pipeline-tests-final.log](../../../runs/luoshi_hil/right-reference-parity-20261027/right_pipeline-tests-final.log) |
| 退出、启动、运行库、原 chunk 回归 | 4 / 4 / 3 / 10 项：同目录 `shutdown-tests.log`、`startup-tests.log`、`runtime-tests.log`、`action_chunk_probe-tests.log` |
| 合成完整接管回合 | [synthetic-verification-002/verification.json](../../../runs/luoshi_hil/right-reference-parity-20261027/synthetic-verification-002/verification.json)：50 条、两段接管共 20 条，原始记录与实际 HIL-SERL replay 重载一致 |
| 用户刚才的真实回合 | [episode-verification/verification.json](../../../runs/luoshi_hil/right-reference-parity-20261027/episode-verification/verification.json)：本回合 87 条、176 个引用图像文件通过；当时累计完整 buffer 95 条，原始数据保留 |

共 48 项针对性测试通过。初次长轨迹对照发现提前 float32 舍入的累计差异，已修正为原脚本的 float64 控制精度，复测通过；初次合成验收命令遗漏 `--allow-diagnostic`，补齐参数后的验收见上述 `synthetic-verification-002`。失败日志保留，未冒充通过。

## 本次实机记录说明

`right-live-demo-20261027-212945` 的终止由旧版 5 cm / 10° 限制触发。本回合 `power_off_confirmed=true`、`robot_cleanup_confirmed=true`，回调最大间隔约 1.665 ms，数据正常导出。这验证了上次修复的停止/下使能/保存退出路径；不等于新 1.3 m / 145° 参数已经实机复测。

重新使用[操作说明](../../1027-luoshi-right-collection.md)第 2 节的命令即可，动作速度和现有 buffer 契约兼容。新建回合目录，保留当前选定的 buffer 目录；新的启动提示应显示 `范围 1.3 m / 145°`（若用户随后修改原脚本，以新打印值为准）。

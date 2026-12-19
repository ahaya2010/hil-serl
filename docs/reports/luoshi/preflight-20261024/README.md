# 实机前 P0：安装草稿与数据契约验收

2026-10-24。今天完成了能在无实机情况下检查的配置和数据链；**没有连接机械臂、夹爪、相机或鼠标，没有真人参与**。[返回总目录](../../../luoshi-work-index.md) · [三天现场计划](../../../luoshi-three-day-demo-20261024.md)。

## 安装配置准备

生成脚本：[verify_luoshi_preflight.py](../../../../scripts/verify_luoshi_preflight.py)。本次草稿在 [configs/local/luoshi-pedestal.draft-v2.json](../../../../configs/local/luoshi-pedestal.draft-v2.json)，属于忽略的部署配置，不进入 Git。

已把观测与驱动两处安装矩阵同步为中央立柱：两基座原点 x=±0.04 m、z=1.3 m，旋转采用照片候选值。输入轴暂按世界坐标定义，鼠标映射使用对应安装旋转的逆；两臂共 12 个分量的坐标往返计算通过。物理鼠标的轴序、符号与按钮尚未测量。

配置明确保留 `calibration_status=unreviewed`、驱动未审核、夹爪协议未核实、相机序列号未填；离线格式检查通过，**live 检查按预期拒绝**。TCP 仍为模板占位，workspace 仍为旧模板的基座坐标边界，必须现场测量后替换；不能只把 reviewed 改为 true 就使用，也不能从照片推断安全工作区。

| 明天要补的现场证据 | 验收内容 | 优先级 |
|---|---|---|
| 两臂型号/固件/SDK 身份 | W4C4A2 模型与现场 W4C1C5 的对应关系、左右映射 | P0，读状态阶段 |
| AG-165-90 | 精确协议、接线、初始化、开闭方向、实际反馈、夹持与掉落识别 | P0，运动前 |
| 安装与工具 | 法兰绕轴角、完整外参、TCP、负载/重力设置、可达工作区 | P0，遥操前 |
| 鼠标方向与接管 | 每侧 6 轴小步验向，切臂、停止、超时、回中交还 | P0，采数据前 |
| 三路相机 | 设备身份、实际视角/ROI、遮挡、曝光、时间戳 | P0，采数据前 |
| 真实标签与 learner | 成功/近成功负例、分类器验证、策略版本切换与恢复 | P1，D1 晚～D2 |

夹爪协议限制与现场检查见 [AG-165-90 说明](../../../luoshi-ag16590.md)。不把近似固定夹爪的仿真结果当成夹持验收。

## 数据链实际检查

使用现有 `DualHILEnv`、journal、导出和成对 replay 提交，backend 为 synthetic。测试按键模拟 policy→human 状态切换；这些记录虽然使用实机协议的 action_source 字段，仍带 synthetic 域，**不是真人示教**。

| 情况 | 保存情况 | reward / terminal / truncated / mask |
|---|---|---|
| 成功 | 6 步，终局完整 | 1 / true / false / 0 |
| 任务失败 | 6 步，终局完整 | 0 / true / false / 0 |
| 1 秒超时后标失败 | 20 步，保留 timeout 与标签来源 | 0 / true / false / 0 |
| 未标注退出 | 5 步原始记录保留，outcome=aborted | 不导入训练、不伪造最后 reward |
| 三条成功 collect | 18 步，按回合 train/val/test 各一条 | 导出与 split 检查通过 |

前三条在线轨迹合计 32 步，26 步走模拟 human 分支；online 与 correction 文件分开保存，commit 后重读数量和逐条配对检查通过。最终报告：[report.json](../../../../runs/luoshi_hil/preflight-20261024-v2/report.json)，原始日志/数据/buffers 在 `runs/luoshi_hil/preflight-20261024-v2/`。

第一次验收脚本把提交函数会清空的 pending correction 列表当作检查期望，导致“已存数量对比空列表”的断言失败。修正检查工具为复制列表后完整重跑通过；原始记录留在 `runs/luoshi_hil/preflight-20261024/`，未删除或当成已通过证据。运行时的 journal/replay 逻辑没有因此改动。

## 冻结的 v1 终局契约与未完成项

当前实机入口定义为 **manual-label finite-horizon v1**：成功、显式失败、到达时限后人工标注都是 MDP terminal，mask=0；未标注退出保留诊断但不进入训练。采集、导出、online replay 的语义一致。时间上限不是 `truncated=True`，这点已实际检查并明确冻结。

MuJoCo 则采用几何成功/失败 terminal、时间上限 truncated 且 mask=1；它的任务域、奖励与实机不同，不能混入同一 replay。如果以后需要实机 time-limit bootstrap，必须同时修改环境、journal、export、replay 契约和版本，再验证，不能只改 Gym 返回值。

实机配置的 `classifier_keys=[]`，当前没有自动奖励分类器接入；需要真实正负例后训练和验收。当前 BC→SAC 的结构转移只在 small-CNN 仿真路径实现，实机 ResNet 入口仍按原生 demo buffer + online correction 路线启动。它们是 D1/D2 的明确待办，不计入今天已打通项。

## 重新运行（不打开设备）

```bash
conda activate hilserl
OPENBLAS_NUM_THREADS=1 python scripts/verify_luoshi_preflight.py \
  --output runs/luoshi_hil/preflight-repeat \
  --draft-config configs/local/luoshi-pedestal-repeat.draft.json
python scripts/luoshi_hil.py check --config configs/local/luoshi-pedestal.draft-v2.json
```

输出和草稿必须使用新路径。最后一条只是离线格式检查；`--live` 也只检查配置，但当前草稿应被拒绝。真实设备操作继续使用运行手册，必须在现场完成上述缺项。

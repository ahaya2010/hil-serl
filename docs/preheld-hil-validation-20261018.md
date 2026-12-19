# 预夹持 HIL 软件准备与复查记录（2026-10-18）

使用方法见 [完整操作手册](1019-preheld-hil-runbook.md)。本次完成的是可执行的软件流程与离线验证；没有启动真机控制或相机视频流。为补本地配置，只读枚举了 RealSense 设备：发现两台，依据已有 wrist_1 序列号唯一确定 wrist_2，安装视角仍需首条数据预览确认。

## 实现范围

- 新实验名 `hil_preheld`，与旧的 `fr3_preheld` 离线转换占位环境区分。
- 回合外开闭夹爪和手动复位，回合内六维预夹持动作；采集、online、evaluate 共用同一个 Gym 环境。
- 鼠标左键或 t 接管后保持人工状态，松键保持，p 明确交还；y/f 的人工结果在终止 transition 返回训练脚本前确定。
- 双腕 + 全局 RGB、19维实测状态、独立夹爪反馈、动作来源/回执、因果时间戳和独立回合日志。
- 成功 demo 按完整回合划分；在线全部 transition 与人工子集分别进入原有两个 buffer；任务/相机/标定/控制契约不一致时拒绝混用。
- 复用原 BC/SAC 训练；回合结束上传，回合开始前应用新参数；独立评估不向训练 buffer 写入。

## 执行的验证

| 检查 | 结果与证据 |
|---|---|
| 新增离线测试 | 13 项通过，覆盖接管保持/交还、冲突输入、停止/陈旧输入、终止零指令、成功/失败、超时先停止后标注、废弃恢复、完整回合划分、任务混用拒绝、回执/终止损坏拒绝、夹爪仅回合外、spec-only 无设备副作用 |
| 既有采集测试 | `test_fr3_usb_acquisition.py` 17 项通过；含因果时间戳、状态插值、输入过期、原始记录恢复与导出 |
| Python 编译检查 | 121 个相关 Python 源文件编译通过，使用 `compile()` 避免改写仓库中已有的 pyc |
| 空白/补丁检查 | `git diff --check` 通过 |
| 合成采集和导出 | 4 条完整示范，按2/1/1回合分为 train/validation/test；三路图像、动作和标签检查通过 |
| 真实 BC 训练代码 | GPU执行2次更新；完整状态恢复、恢复后动作和下一步更新一致性通过 |
| 真实 SAC actor/learner | GPU执行3次 learner更新；24条在线 transition、9条人工纠正；三个回合均含 policy→human→policy 切换 |
| 参数下发 | 演练确认 actor 在停止/复位期间接收参数，下一回合前应用1次更新；在线记录中的 policy_version 随之变化 |
| 模型评估入口 | BC snapshot 和 SAC checkpoint_2 均实际恢复并执行合成回合；人工接管成功被记录为 assisted，自主成功计数为0 |
| 数据预览 | 已生成并查看三相机首/中/末帧与动作/人工来源/奖励图；演练是合成图像，不是相机成像质量验收 |

最终完整演练：

```bash
PYTHONDONTWRITEBYTECODE=1 \
  "$HOME/miniforge3/envs/hilserl/bin/python" scripts/verify_hil_preheld.py \
  --output runs/hil_preheld/verification-20261018-v6 --training
```

该目录已存在，重跑请用新目录。证据：

- [完整演练结果](../runs/hil_preheld/verification-20261018-v6/report.json)
- [BC 报告](../runs/hil_preheld/verification-20261018-v6/bc/report.json)
- [Actor 报告](../runs/hil_preheld/verification-20261018-v6/rl/actor_summary.json)
- [Learner 报告](../runs/hil_preheld/verification-20261018-v6/rl/learner_summary.json)
- [SAC 恢复评估日志](../runs/hil_preheld/verification-20261018-v6/eval-sac.log)
- [BC 恢复评估日志](../runs/hil_preheld/verification-20261018-v5/eval-bc.log)
- [单元测试日志](../runs/hil_preheld/unit-tests-20261018-final.log)

这些 synthetic success 是脚本注入的验收标签，不能作为插拔策略成功率，也不是训练效果报告。

## 复查中发现并修正

1. Gym 的采样观测是 OrderedDict，实际环境返回 dict；预热即使 shape 相同仍会再次 JIT。已统一实际观测容器和 RNG sharding，并在机器人启动前完成预热。
2. learner 与 actor 共用 GPU 时，第一次训练编译/调优可能干扰控制时序。learner 现在先用真实 batch 结构编译两种更新，再开放 server；预热产生的参数和优化器变化丢弃。
3. 原来只在 reset 之前应用新参数，会错过人工等待期间收到的参数。现将应用动作放在 s 之后、启动控制会话之前，并对参数队列加锁。
4. 成功/失败按键不能再多发一次非零策略动作；终止标记发送零增量并保存对应回执、下一观测，再停止与提交标签。
5. 超时后等待人工标签时先停止机械臂；离线测试明确检查等待期间后端不再 active。
6. Orbax 的 SAC 恢复需要绝对路径；评估入口已统一解析，实际恢复测试通过。
7. 全分辨率 raw 开启时不一次性读入整个 episode；数据哈希采用分块读取，避免对数 GB 导出文件额外创建一份完整内存副本。
8. 首次演练暴露当前通用 `resnet` 路径与 EncodingWrapper 的 encode 参数不兼容。本任务固定使用已验证的原 HIL-SERL `resnet-pretrained` 路径，不依赖未通过的分支。

## 现场仍需完成

已建立忽略目录下的 `configs/local/hil_insert.json`、`hil_unplug.json` 和 `fr3_hil_insertion_limits.json`。前两份已继承已有 TCP/偏置/相机配置并补第二腕相机；limits 是保留原空中配置数值的**未核实草稿**，没有提升限值或修改负载。两份任务配置的训练缓存容量为50,000，考虑了本机主存和初始 demo 保留。

重力补偿修复后需要确认新的负载/TCP/力坐标和接触工位限值、填入实际连接器的夹爪参数，然后运行配置检查及一条真实示范验收。第一条需核对实体按键、三视角与六轴方向、夹持反馈、持续20 Hz、接管/交还/停止及手动复位。所有真实运动与插拔成功率当前均未验收。

洛石后端尚未实现；手册写明了需要对接的 SDK/控制/反馈边界，上层数据、操作和训练可以复用。不能把这个状态描述为“已经能连接洛石”。

# AR-5 双臂软件交付检查（2026-10-23）

分支 `wzc/luoshi-1023`。FR3 保存点为 `3f0b7ee`，迁移计划为 `62344aa`。本次未连接、使能或移动机器人/夹爪，也未打开真实相机或鼠标。

入口和完整命令见 [AR-5 操作手册](../../../luoshi-ar5-runbook.md)；精确型号限制见 [AG-165-90 说明](../../../luoshi-ag16590.md)。训练数据、checkpoint、SDK、本机地址和部署配置保留在被忽略的本地目录，未提交到 Git。

## 已实现

- 双臂契约：12 维固定夹爪 Cartesian delta、105 维状态、三路语义相机，20 Hz 策略和独立 50 Hz ServoJ 驱动。
- 单/双鼠标、坐标旋转/轴反向/增益、整对策略接管、回中后显式交还。夹爪只在回合外操作；读反馈不会自动初始化或松爪。
- 原始回合日志、完整成功人工 demo 的 train/validation/test 划分、BC、在线 actor/learner、人工纠正分流、独立评估。
- 双 buffer 先写入并同步，再发布成对提交标记；恢复校验 hash 和 episode/step 唯一性。两路传输编号分别恢复，补发已提交但未确认的数据。中途停止时发送队列与磁盘使用相同回合边界。
- 驱动发送前复查停止/epoch/时效，异常尝试双臂联动停止；未确认停止锁存并阻止新会话。离散 TCP/FK 检查不覆盖整臂或连续路径碰撞，现场仍需控制器保护与实际空间审核。
- AG 协议反馈区分寄存器 ACK、实际运动及停稳；防止初始化重入、退出后队列派发以及错误时间快照。

## 无设备验收

在已有 `hilserl` Python 3.10.21 环境执行。新增串口依赖明确固定为本机已验证的 `pyserial==3.5`；测试期间没有重装或升级训练环境。

小规模训练使用真实 JAX 参数更新，但输入图像、运动和成功标签来自 synthetic。下面的通过表示数据与训练程序能工作，不能解释为机器人学会任务。

| 检查 | 结果与证据 |
|---|---|
| 双臂单元/故障检查 | 106 项通过；涵盖驱动、夹爪、采集、接管、导出、恢复和 CLI；加上原有回归共 171 项，见 [checks.json](checks.json) |
| FR3 回归 | 55 项通过：HIL 13、采集 31、契约 11 |
| FR3 完整训练回归 | [fr3-regression.json](fr3-regression.json)：BC2、SAC3、24 条 online、9 条纠正、1 次参数应用 |
| 离线训练工具回归 | 10 项通过，包含原有 6 维动作兼容性 |
| 完整双臂训练/恢复 | [training.json](training.json)：4 条 demo；BC 2 次更新后精确续训至 3；SAC 3 次更新后续训至 5 |
| 在线数据对账 | 首轮 online/correction 24/9，恢复后 32/12；独立传输编号 31/11，无孤儿提交；32 条数据与 4 个 raw journal 的动作、观测、来源及结束标记逐项一致 |
| 独立模型评估 | BC/SAC checkpoint 均恢复，脚本接管成功各记 assisted=1、autonomous=0，评估不写训练 buffer |
| 持续运行 | [soak.json](soak.json)：1804.80 秒有效 transition 时间、180 回合、36000 条 online/15480 条 correction、3600 次接管；p95 50.22 ms、p99 51.14 ms、最大 60.17 ms；180 次成对提交且无孤儿文件 |
| 编译与补丁 | 全包 compileall、补丁空白与提交范围检查；详细记录见 `checks.json` |

下面是已核对的合成 online 回合：三路灰度图只用于通路检查；第 2–4 步人工接管，终止时动作归零。此图不是实机拍摄或真实任务成功证据。

![合成双臂回合的三路图像、动作和人工接管标记](online-preview.png)

原始演练位于本地：

```text
runs/luoshi_hil/verification-20261023-final2/
runs/luoshi_hil/soak-20261023-final/
```

完整验证命令：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=serl_robot_infra:serl_launcher:examples \
  "$HOME/miniforge3/envs/hilserl/bin/python" -m unittest discover -s tests -p 'test_luoshi*.py' -v
"$HOME/miniforge3/envs/hilserl/bin/python" scripts/verify_luoshi_hil.py \
  --output runs/luoshi_hil/verification-new --training --resume
"$HOME/miniforge3/envs/hilserl/bin/python" scripts/soak_luoshi_hil.py \
  --output runs/luoshi_hil/soak-new --seconds 1800
```

最终控制源文件 hash 存在每份 session 的 contract 中；改变控制、坐标、标定或相机配置会拒绝混用已有数据/模型。在线 `policy_version` 是本次 actor 进程内的参数应用计数，重启后重新计数；它不是全局 learner 更新号，也不能单独定位某份 checkpoint。独立 evaluate 另记录所选 checkpoint 的精确 hash。

部署复查已补齐 `scripts/luoshi_python.sh` 与 actor 子进程的 vendor 路径继承。本机隔离安装的 ZED binding、RealSense、HID 和串口模块均完成纯导入检查；没有创建设备实例。最后补充的原子 JSON 写入使用唯一临时文件名，避免崩溃残留阻塞重试；这一故障路径有独立测试，并在最终单元/FR3 采集回归及 [20 秒采集/成对提交复测](storage-followup.json)中通过。长时运行在该临时文件命名调整前已启动，控制、格式与校验逻辑相同，其证据范围为持续运行与正常提交路径。

## 周一前仍需现场完成

1. 核实 **AG-165-90 精确型号/固件的协议**和接线。公开 AG V2.6 手册未列出此精确型号；当前支持两路独立主机串口。若接珞石末端 RS485 或共享一条总线，须先实现对应通信层。
2. 填入现场 SDK/控制器匹配依据、左右基座/TCP/负载/工作区、相机序列号/ROI和鼠标设备/方向。模板故意保持未审核状态，不能直接启用。
3. 检查每臂六轴方向、停止与故障恢复、两臂小幅保持/运动、夹爪初始化和夹持反馈，以及至少 10 分钟真实 RGB/深度采集时序。
4. 完成一条真实 demo → 导出 → BC → 独立 rollout → 接管/交还 → buffer 保存与重启的小规模 rehearsal。真实成功率必须另做试次统计。
5. 真实物理仿真仍缺左右模型/惯量/碰撞、夹爪与夹指、安装标定和任务几何/接触参数。需要据此重建 AR-5 场景、生成新仿真 demo/HIL 数据、预训练及 rollout 验证。旧 FR3 数据/权重未直接转换成 AR-5 可执行策略。

当前支持预夹持插入/拔出；回合内抓取/释放、力控制、完整碰撞规划和 BC 权重自动注入 SAC 不在此版本中。先采新机器人真实 demo 的数据路径已经实现，实机可用性以现场验收为准。

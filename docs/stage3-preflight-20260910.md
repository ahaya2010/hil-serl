# 第 6～9 天前置复现与执行安排

## 1. 当前决策门

用户已同意进入无头仿真与离线训练，并要求先推送已提交版本、干净复现第二阶段并留档。当前已提交版本为 `2a37247a773fc1320db15622dbbf6640d15c7ed0`。

| 前置项 | 当前状态 |
| --- | --- |
| 干净源码检出 | 已建立 detached worktree，起始 `git status --porcelain` 为空 |
| 导入来源隔离 | 通过；`serl_launcher`、`nubelax`、`franka_env` 均来自干净检出 |
| `reproduce_stage2.sh` | 已通过并归档：19/19 协议、9/9 GPU 基线、1000 步联调、checkpoint 读回 |
| Git push | 用户已确认继续，实际尝试失败：HTTPS 无凭据；SSH 身份 `ahaya2010` 无上游写权限 |
| 仿真实现与依赖安装 | 等上述前置项通过后启动 |

用户确认后已向当前 origin 尝试推送。HTTPS 在读取用户名阶段失败；使用同一仓库的 SSH 地址重试，GitHub 返回 `Permission to rail-berkeley/hil-serl.git denied to ahaya2010`。SSH 认证本身成功，因此问题是仓库写权限，不能仅靠重试或补一个同账号 HTTPS token 解决。两次命令均返回 128，远端没有接收提交；未修改 origin，未尝试 force push。主工作区 `docs/plan-0909-2.md` 新增的审查文字保持原样。

后续需要一个当前账号有写权限的开发仓库 URL，或明确将推送从前置条件改为后补事项。已提出可继续本地仿真、认证/写权限补齐后再推送的选项；收到选择之前保留原先的先推送再仿真顺序。

## 2. 干净复现方式

检出位置：`/tmp/hilserl-stage2-clean-UwPs8w/repo`。沿用已锁定的 `/opt/conda/envs/hilserl` Python 环境，本次验证的是干净源码复现，不是从空操作系统重新安装依赖。

本地 editable 包此前注册到主工作区，因此通过本次命令专用的 `PYTHONPATH` 优先加载干净检出，并在启动前逐一断言模块 `__file__` 位于新目录。没有改动全局 Python 环境或主工作区安装路径。

```bash
git worktree add --detach /tmp/hilserl-stage2-clean-UwPs8w/repo 2a37247
cd /tmp/hilserl-stage2-clean-UwPs8w/repo
env PYTHONPATH="$PWD/serl_launcher:$PWD/serl_robot_infra" \
  bash scripts/reproduce_stage2.sh
```
这是工程目录,https://github.com/rail-berkeley/hil-serl;我现在要在本机上复现这个工作,真机还没准备 ,你看下docs  相关内容,你就知道了.我现在   仿真环境搭建起来, 直接做一个计划 .⠈完整,可执行.
上面的路径是本次已经创建的检出；重复创建时应使用新的目录。脚本依次执行 19 项协议测试、9 项 GPU 基线、1000 步 Actor/Learner 联调、checkpoint 读回和审计。历史报告不覆盖，产物完成后复制到主工作区的持久目录，并核对 SHA-256。

本次持久归档：[clean-20260910T040502Z](reports/stage2/clean-20260910T040502Z/README.md)。协议检查 19/19（18.005 s），基线 9/9；整链时间 `04:06:24～04:08:08 UTC`，实际运行 1000 步、10 轮更新、100 条纠正，接收 6 次参数广播，checkpoint 读回 state.step=20。98 个源码 SHA 与提交一致；87 个产物 SHA 与干净检出生成值一致，跨账户读取校验通过。

Git push 已执行但被 GitHub 权限拒绝，因此尚未进入依赖安装或仿真训练。后续提供可写目标或明确调整前置条件后，再依下表开始实现。

## 3. 第 6～9 天执行顺序

| 阶段 | 实施内容 | 验收产物 |
| --- | --- | --- |
| 第 6 天：无头物理基线 | 在独立锁定约束下安装 MuJoCo；验证 EGL 离屏渲染；用圆柱 peg 和凸几何组合孔建立模型，使用物理引擎处理接触；初始化、限位、暂停、退出与清理均可测试 | MuJoCo/驱动/渲染后端版本、模型 XML、双视角非空图像、接触和动作边界测试 |
| 第 7 天：环境与数据 | 对接 `(1,19)` state、双路 `(1,128,128,3)` 图像和六维动作；按 seed 随机化 XY/yaw/roll/pitch、摩擦、间隙及控制延迟；生成成功与失败轨迹，记录实际动作和硬指标 | 至少 100 个 episode，随机参数清单、终止统计、JSONL 时序、可读数据与图像/视频样例 |
| 第 8 天：BC 与回放 | 按 episode 划分训练和验证集；读取示范并验证 replay 前后帧关系；使用仓库 BC 实现训练 1000 次更新，记录学习曲线；保存并从磁盘恢复模型和优化器状态 | BC checkpoint、1000 次实际更新记录、离线误差及独立 seed rollout 结果、恢复一致性检查 |
| 第 9 天：奖励分类器与交付 | 从独立 episode 的成功/失败状态训练现有分类器；报告样本数、precision、recall、混淆矩阵与误报样例；整理单命令复现与阶段报告 | 分类器 checkpoint、独立验证报告、全过程 wall-clock 日志、完整 SHA-256 清单 |

若到第 7 天无法得到足够正样本，先修正几何和示范生成器，不通过重复同一终态充当独立样本。分类器不能替代插入深度、过力、越界等硬终止规则。

六维策略保持基坐标系 `delta_xyz + delta_rotvec`，固定夹爪；状态姿态仍用 Euler xyz。原计划中的 `delta_rpy` 不作为增量实现依据。MuJoCo 图像需显式转换为第二阶段约定的 BGR；模型不能因字段名字相同就省略坐标和单位测试。

BC checkpoint 只用于 BC 恢复和评估，不直接加载进 SAC。仿真统计不作真实线束插接成功率承诺；柔性线束、真机遥操作和实际相机标定不计入本阶段已完成项。

## 4. 统一归档标准

每次运行在 `docs/reports/stage3/` 建立唯一报告目录，大体积产物放在该目录下由 Git 忽略的 `runs/`；小体积配置、统计和 SHA 清单进入版本控制。

- 运行身份：Git 提交、源码 SHA-256、Python 与依赖版本、模型 XML/随机化配置、种子列表、数据划分清单。
- 时间：UTC 起止时间、单调时钟 elapsed seconds、仿真物理时间、各训练阶段 wall-clock；首次编译与训练更新耗时分别记录。
- 数据：episode UUID、观测/动作时间戳、原始和实际动作、终止原因、成功/过力/越界/超时计数。
- 模型：BC 与分类器分别保存 checkpoint；校验实际更新步数、参数有限性及磁盘恢复一致性。
- 可读性：目录 `0755`、文件至少可供审查账户读取；生成仓库相对路径 SHA-256 清单，归档后再读回校验。

本阶段交付后再次停在审查节点。若出现 NFS 卡顿，保留失败日志并暂停长时任务，先核对挂载和宿主机日志，不把缺失产物记录为通过。

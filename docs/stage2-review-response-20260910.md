# 第二阶段审查回应与进入第 6～9 天前的执行计划

## 1. 结论与核对范围

本次按实际文件、权限、进程、测试和模型产物复核，暂不开始第 6～9 天。审查中的“脚本和测试不存在”“报告目录为空”与当前工作区不符；但**代码未形成 Git 提交、产物没有集中归档且目录仅所有者可访问**是实际交付缺陷，应当修正。

核对工作区：`/mnt/training-model/algorithm/zhichao.wang/workspace/hil-serl`。整改开始时 Git HEAD 为 `c32939bccb65f3b8c43a9f9add3d322d4ab0264a`，阶段一、二新增文件仍为 untracked。因此仅 clone 上游提交不能获得这些文件。当前没有足够证据判断审查者当时使用的路径、Git 工作树、容器或挂载命名空间；不能把这种差异归因为已证实的文件系统损坏。

## 2. 逐项回应

| 审查项 | 本次直接核对 | 处理 |
| --- | --- | --- |
| `scripts/verify_stage2.py` 缺失 | 存在，真实启动 Mock、原始 `train_rlpd.py` Learner/Actor，检查数据和同步 | 保留并加强 checkpoint 读回；重新运行 |
| `run_stage2_learner.py` / `run_stage2_actor.py` 缺失 | 确实没有这两个文件；当前两份阶段文档也未引用它们 | 入口统一为 `examples/train_rlpd.py --learner/--actor`，无需重复包装 |
| `inject_corrections.py` 缺失 | 没有该脚本；注入在 `examples/experiments/nubelax_mock/config.py` 的 `ScriptedIntervention` | 文档明确每十步注入零动作的验证用途 |
| 一键复现入口 | 原先为 Python `verify_stage2.py`，没有独立 shell 包装 | 新增 `scripts/reproduce_stage2.sh`，串行执行完整验收并保留日志 |
| `scripts/` 只有 placeholder | 实际原有 `verify_stage1.py`、`verify_stage2.py`，没有 `stage_smoke_test.py` | 用审计 JSON 记录源码路径和 SHA-256，消除快照歧义 |
| Mock 实现在 experiment 目录 | 实际是 `serl_robot_infra/nubelax/{mock_server,env}.py`；experiment 目录只有配置和包入口 | 文档按实际路径核对，不移动已经验证的模块 |
| `docs/reports/` 为空 | 实际已有 6 份阶段一、二 JSON/log | 历史报告保留，新复核集中在 `docs/reports/stage2/` |
| checkpoint 和数据不存在 | 原报告明确的仓库旁目录存在，约 396 MB；但根目录权限为 `0700` | 复制到仓库内审查归档，赋予目录遍历和文件读取权限，逐文件核对 |
| 18 项测试不存在 | `tests/test_stage2.py` 中有 18 个 unittest 测试 | 补一项动作映射测试后重跑；原 18 项声明保留为历史结果 |
| 9 项基线不存在 | `scripts/verify_stage1.py` 通过内部 check 函数执行 9 项验证，不以 `test_` 命名 | 重新运行并保留 JSON/log |
| 指定英文句子污染文档 | 全文检索当前 docs/scripts/tests 没有该句 | 无文本可删除，不修改为并不存在的“清理完成”记录 |
| 6/7 维动作不一致 | 策略空间 `(6,)`；环境追加夹爪 0 后发送 `(7,)`，回传执行动作取前六维 | 新增通过真实 HTTP 的维度/逐轴顺序/固定夹爪/错误维度拒绝测试 |
| shell、environment 权限和挂载异常 | 本次登录与非登录 shell 正常；environment、reports 可访问；原 stage2 子目录不存在 | 保存有超时的命令探针、目录读写/fsync 和跨账户验证，保留历史故障不确定性 |

上述核对不能证明另一个会话从未发生超时或拒绝访问；只能说明审查给出的文件列表与本次工作区不一致。

## 3. 本次整改及验证

- 原始产物副本：[runs/original-20260910/](reports/stage2/runs/original-20260910/)。原目录保持不变；副本逐文件比较应完全一致，SHA-256 见 [original-files.sha256](reports/stage2/original-files.sha256)。
- 新增 `scripts/reproduce_stage2.sh`，完整运行协议检查、第一阶段 GPU 回归、1000 步联调和 `scripts/audit_stage2.py`。产物采用唯一目录，不覆盖上次结果。
- `verify_stage2.py` 将生成目录权限从 `mkdtemp` 默认的 `0700` 改为 `0755`，并读回最终训练 checkpoint，核验 state.step=20 且参数有限。新脚本设置 `umask 022`。
- `audit_stage2.py` 记录主机、UID、挂载命名空间、Git HEAD/工作树、源码 SHA-256、NFS 信息、目录读写耗时以及全部产物大小和 SHA-256。
- 数据和 checkpoint 在 `docs/reports/stage2/runs/` 本地归档，由该目录的 `.gitignore` 排除；Git 保存代码、文档、报告和校验清单。版本控制与二进制交付分别可核对。

本次一键复核已通过，报告目录：[recheck-20260910T031217Z-7Iba/](reports/stage2/recheck-20260910T031217Z-7Iba/)。运行结果如下：

| 检查 | 本次结果与证据 |
| --- | --- |
| 协议及异常测试 | 19/19，18.195 s；[unit.log](reports/stage2/recheck-20260910T031217Z-7Iba/unit.log) |
| GPU 基线回归 | 9/9；[baseline.json](reports/stage2/recheck-20260910T031217Z-7Iba/baseline.json) |
| 1000 步联调 | 03:13:41～03:15:30 UTC；1000 条在线数据、100 条纠正、10 轮更新、6 次参数广播、200 次纠正图像抽样通过；[integration.json](reports/stage2/recheck-20260910T031217Z-7Iba/integration.json) |
| checkpoint 读回 | 实际读取本次 `checkpoint_9`，state.step=20、全部策略参数有限 |
| 原始产物 | 79 个文件逐字节比较一致，`nobody` 账户对 79 个文件 SHA-256 校验全部通过；[readability.log](reports/stage2/original-readability.log) |
| shell 与目录 | 登录和非登录 shell 分别约 2.5/1.4 ms；三个目录读写/fsync 约 7.6～10.8 ms，通过；[audit.json](reports/stage2/recheck-20260910T031217Z-7Iba/audit.json) |

本次 [运行产物](reports/stage2/runs/hilserl-stage2-55m402eo/) 与原始副本合计约 791 MB。源码 SHA-256 和本次全部产物 SHA-256 记录在 audit JSON。审计中的 Git HEAD 是运行时尚未提交的上游基线；交付提交收录的是该清单对应的源码，提交后再核对源码哈希，不将上游 HEAD 冒充本次代码版本。

新的源码、测试、依赖与报告形成一次本地交付提交，另提供 `docs/reports/stage2/source.bundle` 供拥有上游基线的克隆获取该提交。未推送远端。原业务 DOCX、原始 `plan0909.md` 和已有 pycache 不纳入交付提交；已有 `AGENTS.md` 内容不修改。

## 4. 文件系统调查边界

当前工作区挂载为 NFSv4.1，选项包含 `hard,timeo=600,retrans=2`。hard NFS 在服务端或网络故障时可能阻塞 I/O；这是可能的机制，**本次没有观测到该故障，也没有证明它就是审查超时的原因**。系统盘与共享盘均有空余空间。

原始产物的 `0700` 能解释其他 UID 访问该目录失败；不能解释审查中所有目录的失败。`environment/`、`docs/reports/` 及上级路径本次为 `0755`。已对新归档做可读性修正，不全局 chmod、不重挂载、不修改 shell 启动配置。

容器禁止读取 `dmesg`，无法核对宿主机 NFS 重连、I/O 错误或历史卡顿记录。若审查账户再次遇到挂起，记录时间、主机、UID、工作区绝对路径及 mount namespace，与本次 audit 比对；随后检查宿主机 NFS 客户端/服务端日志。不能在缺乏故障证据时声明“坏挂载已修复”。用户态 timeout 也不保证能立即终止内核不可中断的 NFS I/O。

## 5. 第 6～9 天之前的执行顺序

| 顺序 | 工作和交付 | 验收标准 | 状态 |
| --- | --- | --- | --- |
| P0，约半天内 | 统一路径与源码快照，逐项纠正文档，形成相关代码的本地提交 | 可按提交找到脚本、测试、配置；审查副本的源码 SHA 与运行清单一致 | 已完成 |
| P1，约半天内 | 归档历史产物、权限与全量校验，记录目录读写/fsync | 全部归档文件可读取；原副本字节一致；其他 UID 校验通过 | 已完成 |
| P2，约半天内 | 从零运行 19 项协议检查、9 项 GPU 基线、1000 步联调和 checkpoint 读回 | 19/19、9/9，1000 条在线数据、100 条纠正、10 轮更新，state.step=20 | 已完成 |
| P3，审查窗口 | 在审查者实际会话按同一提交及同一命令核对 | 报告、源码与产物一致；指定目录可读，无复现中的 I/O 卡顿 | 待你审查 |
| 故障条件分支 | 若 P3 仍挂起，暂停 GPU/仿真跑批并核对宿主机/NFS日志 | 确认故障层、恢复目录访问并重新通过 P1/P2 | 仅故障复现时执行 |

P0～P2 完成后交付；P3 未通过前不进入 MuJoCo/EGL 或插孔训练。仿真开始前采用本阶段固定六维策略契约；若改为学习夹爪的七维策略，必须显式升级配置与数据版本，不能仅放宽服务的 shape 校验。

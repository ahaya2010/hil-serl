# 提交 2a37247 的干净复现

本次从 `2a37247a773fc1320db15622dbbf6640d15c7ed0` 创建独立 detached worktree，初始 Git 状态为空，复现后 tracked source diff 仍为空。复用锁定的 `hilserl` Python 环境；通过本次专用 `PYTHONPATH` 与 `__file__` 检查确认本地包来自新检出，不使用主工作区尚未提交的源码。没有重建全部系统依赖。

运行命令为 `bash scripts/reproduce_stage2.sh`，检出位置 `/tmp/hilserl-stage2-clean-UwPs8w/repo`。脚本本身、三个学习/环境进程的源码均与已提交版本一致。

| 证据 | 结果 |
| --- | --- |
| [unit.log](unit.log) | 19/19，18.005 s |
| [baseline.json](baseline.json) / [baseline.log](baseline.log) | 9/9，包含 GPU 运算、BC/SAC 和分类器更新 |
| [integration.json](integration.json) / [integration.log](integration.log) | 1000 步、10 轮更新、100 条纠正、6 次参数广播，最终 checkpoint 实际读回 step=20 |
| [audit.json](audit.json) | 运行身份、Git 状态、源码及原始产物 SHA-256、目录探针 |
| [archive-verification.log](archive-verification.log) | 98 个源码与 Git 提交一致，87 个归档文件与原始生成值一致 |
| [files.sha256](files.sha256) / [readability.log](readability.log) | 主工作区归档的相对路径清单，非 root 账户完整读取校验 |

原始 JSON 中的路径保留为运行时路径，不重写历史证据。目录对应关系：

- 原报告：`/tmp/hilserl-stage2-clean-UwPs8w/repo/docs/reports/stage2/recheck-20260910T040502Z-sgn0/`。
- 持久报告：当前目录 `docs/reports/stage2/clean-20260910T040502Z/`。
- 原产物：`/tmp/hilserl-stage2-clean-UwPs8w/repo/docs/reports/stage2/runs/hilserl-stage2-axbasj_g/`。
- 持久产物：[../runs/clean-20260910T040502Z/](../runs/clean-20260910T040502Z/)，包含 checkpoint、数据、episode JSONL 及 Mock/Actor/Learner 日志。

在主工作区根目录检查归档：

```bash
sha256sum -c docs/reports/stage2/clean-20260910T040502Z/files.sha256
```

本次验证通过后所有训练和 HTTP 子进程均已退出。Git push 仍等待确认团队开发远端；原因和第 6～9 天安排见 [阶段前置记录](../../../stage3-preflight-20260910.md)。

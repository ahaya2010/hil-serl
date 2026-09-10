# 第二阶段审查证据索引

先阅读 [审查回应和执行计划](../../stage2-review-response-20260910.md)。当前服务器上的归档如下；`runs/` 和 `source.bundle` 不纳入 Git，复制审查材料时需另行传递它们。

进入第 6～9 天前新增的独立干净检出复现见 [clean-20260910T040502Z](clean-20260910T040502Z/README.md)：19/19、9/9、1000 步联调和 checkpoint 恢复通过，附相对路径 SHA-256 与跨账户读取日志。

| 材料 | 路径 |
| --- | --- |
| 首次 1000 步产物原样副本 | [runs/original-20260910/](runs/original-20260910/) |
| 原副本全量 SHA-256 | [original-files.sha256](original-files.sha256) |
| 原副本跨账户可读验证 | [original-readability.log](original-readability.log)，79/79 |
| 本次全部测试与审计报告 | [recheck-20260910T031217Z-7Iba/](recheck-20260910T031217Z-7Iba/) |
| 本次 1000 步产物 | [runs/hilserl-stage2-55m402eo/](runs/hilserl-stage2-55m402eo/) |
| 本次全量 SHA-256 | [files.sha256](recheck-20260910T031217Z-7Iba/files.sha256) |
| 本次跨账户可读验证 | [readability.log](recheck-20260910T031217Z-7Iba/readability.log) |
| 可携带的本地交付提交 | `source.bundle`，基于上游 `c32939b`；可用 `git bundle verify` 校验 |

在仓库根目录，以审查者自己的账户验证读取和文件完整性：

```bash
sha256sum -c docs/reports/stage2/original-files.sha256
sha256sum -c docs/reports/stage2/recheck-20260910T031217Z-7Iba/files.sha256
git bundle verify docs/reports/stage2/source.bundle
bash scripts/reproduce_stage2.sh
```

SHA 清单使用仓库相对路径，可以连同 `runs/` 一起迁移。新复核每次建立独立目录并打印路径，旧报告不会被覆盖。仅 clone 上游远端不会得到未推送的本地提交或 `runs/`；需要获取本次提交及二进制归档，才能检查完全相同的材料。

本次审计记录主机、UID、Git 状态、挂载命名空间和源码哈希。目录清单与审查环境不一致时先对比这些字段。`dmesg` 权限不足单独记录，不作为已排除 NFS 历史故障的证据。

# BC连续rollout入口

## 运行

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/rollout_luoshi_v5_bc.sh
```

只需启动一次命令。每轮仍由操作者按s准备、鼠标回中后按p启动策略；脚本不自动按s或p。默认BC5500、确定性策略、120秒、当前v5配置、公共replay、图像保存和评测参数均保持不变；原checkpoint环境变量覆盖和附加参数仍可用。

- y：任务终止并保存；按现有配置独立法兰−Z后退3cm，再返回与r相同的固定XYZ和朝向。完整复位成功后创建新的独立online目录，等待s/p。
- f/x：仍暂停等待r确认复位；复位完成后进入下一轮准备。q跳过复位并退出整个循环。
- 任务内或准备阶段q：退出整个循环。
- 任务异常、复位未完成、报告缺失或读取失败：停止，不自动重试。无y/f/x的超时结束也停止，避免未复位就连续开始。

每轮数据、成功失败标签、人工接管、c/i指标沿用原实现；复位仍独立于任务buffer。每轮重新启动采集进程并生成时间戳唯一目录，因此会重新准备相机/模型；只是省去手动重复执行命令。

## 代码与验证

入口：scripts/rollout_luoshi_v5_bc.sh。每轮复用scripts/luoshi_session.py record及luoshi_env/rollout_reset.py；只有返回码为0且post-trial-reset.json为completed、终止键为y/f/x，才继续下一轮。底层单回合接口仍保持单回合。

离线验证：bash语法通过；隔离临时目录内用模拟录制器验证成功后下一轮再q、失败确认复位后下一轮再q、复位失败立即停止、超时停止，共4种通过；检查每轮目录独立且未传自动开始参数。未连接或运动真实机械臂。

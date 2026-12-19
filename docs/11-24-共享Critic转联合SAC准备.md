# 共享Critic转联合SAC准备

2026-11-24。用户要求先完成完整插入热力图，再用本轮Critic20k和NLL BC1000进行SAC联合训练，配置参考原仓库。

**当前状态：已完成10,000次联合learner更新（新增20k Critic、10k Actor和温度更新），约339.26秒；程序和保存核验通过，但策略明显偏离示教，不替换真机部署模型。**

## 用户已确认的选择

1. 沿用已确认且可迁移的Actor512×3，其他按原仓库USB任务设置；原版Actor256×2不能直接加载现有BC1000。
2. 保留Critic20k共享编码器和Q/target/优化器；其Actor独有头已核验仍等于BC1000。若再次完整复制BC会覆盖共享编码器，Q输入特征会改变。
3. 联合训练预算：10,000 learner steps（新增20k Critic和10k Actor/Temperature更新）。每次learner分别采两次新的256批次。

本轮配置：batch256、Critic:Actor=2:1、γ0.98、三类学习率3e-4、α初值0.01并自动学习、τ0.005、target_entropy=-3、backup_entropy=False、BC正则关闭、终局普通均匀采样、固定67条成功demo和100条failure五五采样。不恢复online_utd后台持续更新，不连接硬件。保留NLL训练的方差头，不重置成0.05。

## 实现和测试

新入口 `scripts/diagnose_luoshi_shared_joint.py`，复用 `training_defaults.learner_update`、`load_diagnostic_snapshot`、逐帧Q差/MSE/NLL及终局校准。

完整恢复 `critic-shared-nll512-20261124-150705/checkpoints/step_00020000`，核对BC父模型 `bc-nll512-history1-20261124-144929/training/checkpoints/step_00001000`。原始冻结数据200个commit当前哈希匹配，近期插错孔更正回合不在此训练快照。

准备阶段帮助和编译通过。一次内存learner冒烟测试：Critic计数20000→20002，Actor/Temperature计数0→1；Actor头、共享编码器、Q网络、温度参数均更新。冒烟模型未保存；随后正式训练已完成，结果见下文。

后续检查点命名按累计Critic优化器次数，即20000+2×learner_step；元数据另记录新增Critic、Actor、Temperature次数，避免把一个learner step与一次优化器更新混淆。评估保留“我的指标”四图和终局校准，训练产物写新目录。

## 本轮运行

输出：`runs/luoshi_hil/insertion-v5/experiments/shared-joint-critic20k-bc1000-20261124/`。

```bash
bash scripts/luoshi_python.sh -B scripts/diagnose_luoshi_shared_joint.py \
  --source runs/luoshi_hil/insertion-v5/experiments/critic-demo-fail-default-20261123 \
  --buffers runs/luoshi_hil/insertion-v5/replay \
  --critic-checkpoint runs/luoshi_hil/insertion-v5/experiments/critic-shared-nll512-20261124-150705/checkpoints/step_00020000 \
  --bc-checkpoint runs/luoshi_hil/insertion-v5/experiments/bc-nll512-history1-20261124-144929/training/checkpoints/step_00001000 \
  --output runs/luoshi_hil/insertion-v5/experiments/shared-joint-critic20k-bc1000-20261124 \
  --learner-steps 10000
```

输出目录已存在时入口会拒绝覆盖；复现实验需换新目录。新结果持续写入`progress.json`、`metrics.jsonl`、`evaluation.json`、`checkpoints/`及`framewise/`，可在[我的指标](http://127.0.0.1:39207/my-metrics)查看新检查点。此过程是固定已采集数据的离线对照，不会重启原来的持续在线Learner，也不调用机器人或相机。

初始化评估：验证动作MSE0.0026443、在线Q差0.0533375、NLL12.2526、α0.0100000。首次联合更新已实际检查：Critic三组优化器计数20000→20002，Actor/Temperature均0→1，Actor头/共享编码器/Q/温度均有参数变化。到联合1000步时MSE0.32147，已明显偏离示教，继续按用户约定完成全预算。

## 完成结果

[实验页面与曲线](../runs/luoshi_hil/insertion-v5/experiments/shared-joint-critic20k-bc1000-20261124/index.html) · [我的指标](http://127.0.0.1:39207/my-metrics)

最终文件夹 `checkpoints/step_00040000` 中的40000指累计Critic更新数：预训练20000＋本次20000；不是本次Actor更新40000。Actor/Temperature各更新10000。所有检查点模型保存后均重新恢复逐值核对，源模型、冻结split/commit和replay文件哈希结束时复查通过。共采样5,120,000条transition，demo/failure各2,560,000条，严格50:50。

| 相同3365验证帧上的指标 | 联合训练前（Critic20k） | 联合训练后（Critic累计40k） |
|---|---:|---:|
| 动作MSE | 0.0026443 | 0.6544613 |
| 动作分量平均绝对值（归一化） | 0.018845 | 0.764430 |
| 标准差均值（tanh前） | 0.019011 | 0.607049 |
| NLL均值 | 12.2526 | 18.4074 |
| NLL中位数 | -17.8501 | 18.0452 |
| 在线Q差均值（示教减纯-Z） | 0.0533375 | 0.0210567 |
| 在线Q差>0比例 | 96.82% | 100% |
| 目标网络Q差均值 | 0.0554313 | 0.0198092 |
| 目标网络Q差>0比例 | 96.91% | 100% |
| α | 0.0100000 | 0.00180280 |

终局校准（固定记录动作，成功真目标1、失败真目标0）：

| 分组 | 初始平均Q | 最终平均Q | 初始Q MSE | 最终Q MSE |
|---|---:|---:|---:|---:|
| 成功训练67条 | 0.97874 | 1.16186 | 0.001430 | 0.036232 |
| 成功验证10条 | 0.96126 | 1.24348 | 0.003304 | 0.065536 |
| 失败训练100条 | 0.01283 | 0.94536 | 0.004015 | 1.114897 |
| 失败验证13条 | 0.00159 | 0.99374 | 0.009918 | 1.179102 |

### 解读

1. 联合训练250步时动作MSE已升至0.38789；2000步一度降至0.23302，5000步为0.37705，最终为0.65446。因此不是只发生一次短暂跳变后恢复。
2. 单一候选纯-Z动作的排序比例最终100%，同时策略动作变得很大。这项指标只能检验特定动作对，不能保证其他方向或组合动作的价值准确。
3. 失败终局平均Q接近1，连训练集失败终局也出现高估；预训练时学到的终局校准在联合训练中退化。普通采样此次仍有7867/20000个批次无终局（39.335%），成功/失败终局累计抽到8732/9965次；不能说终局完全没被采到。
4. 标准差和动作均值都变化。α虽然下降，也没有恢复示教动作。此次没有单因素消融，不能只把原因归结于初始噪声、学习率或共享编码器中的某一项。
5. 此结果说明本轮固定离线数据上的这些设置没有带来改进，不能据此否定实时交互HIL-SERL算法本身；也不能用loss变小代替实机成功率。未进行真机rollout，未修改默认部署检查点。

汇总脚本为 `scripts/summarize_luoshi_shared_joint.py`；阶段数值在`metrics-summary.csv`、完整日志在`training.log`、终局及采样核验在`report.json`，三组对照图已检查可读性。

### 最终策略动作评分补充核验

在相同3365个验证状态下，使用逐帧评估已保存的确定性策略动作（不重新随机采样），在线双Q的算术均值为：策略动作1.552843，示教动作1.499568，平均差0.053275；100%的帧中策略动作评分高于示教动作。策略各轴平均绝对值为[0.77219, 0.40919, 0.92613, 0.88756, 0.87877, 0.71275]，对应示教为[0.05839, 0.00440, 0.00519, 0.00027, 0.00403, 0.00027]，均为归一化动作。

因此，纯-Z候选排序改善并未消除对其他大动作的偏好。这里比较的是网络评分，尚未测得这些候选的真实环境回报。原始逐帧Q保存在`policy-action-q.npz`，汇总在`policy-action-q.json`，复算脚本与日志保存在实验目录。

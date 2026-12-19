# online 数据核验、BC→SAC 与视觉奖励准备

**11-06视觉分类器500步训练已完成：双相机、12训练/2验证，最佳已评估checkpoint为50步；p>0.85的验证精确率20.12%、召回率28.27%，两条验证回合均提前误触发，暂不能接入自动奖励/SAC。模型、曲线和误判样例见[训练结果](11-06-插入视觉分类器训练结果.md)。**


**11-06标注方式确认：用户确认已标完整插入区间，本轮自动将其余帧作为负样本。实际14条标注固定12条训练、2条验证，输入D405＋ZED双路128×128 RGB；已冻结数据，暂未启动真实分类器训练。见[双相机分类器训练准备与命令](11-06-视觉分类器完整区间与双相机训练准备.md)。**


**11-06任务调整：本轮只学习插入。计划以分类器概率严格大于0.85触发奖励1并结束回合；拔出独立复位。奖励模块、负样本标注及分类器入口已调整，尚未接入实机自动奖励/SAC。已有完整插拔数据须派生插入前缀，不能直接混用旧奖励。见[插入任务奖励与分类器调整](11-06-插入任务奖励与分类器调整.md)。**


**11-06最终确认的顺序：数据核验 → 人工阶段标注 → 视觉分类器训练 → 整回合奖励验证 → SAC。** 用户已选择先完成视觉分类器和奖励验证，再训练SAC。正式SAC尚未启动，自动训练队列已停止。人工y/f保留为任务真值用于核验，不再按此前方案直接启动人工奖励SAC；两步SAC预检只检查代码与模型恢复。

日期：2026-11-06。当前：全量逐回合核验进行中；BC→SAC实现及真实观测预检通过，正式SAC等待视觉分类器及整回合奖励验证，不自动启动。视觉分类器缺人工阶段标签，不能声称已完成训练。未连接或移动机械臂。

## 1. 本次数据清点

`insertion-v4/online*` 中有80个带 report 的目录，其中1个是 verify 输出，不是采集回合。实际采集79条：

|记录状态|任务终局|数量|本轮处理|
|---|---|---:|---|
|passed|success|69|完整核验通过后可用于SAC；属于可能有人接管的成功|
|passed|failure|3|完整核验通过后可用于SAC的失败经验，不删除|
|failed|aborted|6|本轮排除，不修改原始数据|
|passed|unlabelled|1|本轮排除，不能猜成功/失败|

用户确认这一批 y 均表示完整插入再拔出。69不是自主成功条数。最终可用数量以全量核验 `summary.json` 的 `eligible` 与 `eligible_outcomes` 为准，不能把目录状态统计当成已通过核验。

逐回合核验沿用 `luoshi_env.verification.verify`：raw step/commit/三池一致性、动作下发与反馈、相机元数据/因果时间、原图固定裁剪与128图逐像素一致、SDK退出、原仓库 MemoryEfficientReplayBuffer 实际回读。批量运行不重复编码视频。相邻步骤复用同一原图的检查结果只缓存8帧，减少机械硬盘重复解压；没有取消比对。

每条额外保存6个均匀采样时刻的双视角联系图，及亮度、暗/亮像素比例、拉普拉斯方差。它们用于筛查黑图、曝光与模糊，不是插入、电气连接或所有时刻可见性的自动证明；不能仅凭清晰度数值宣称任务合格。人工阶段标签仍需查看视频。

## 2. 目录与当前进度

根目录：`/home/operator/Workspace/vla/hil-serl/runs/luoshi_hil/insertion-v4/experiments/`

|子目录/文件|内容|
|---|---|
|`online-audit-20261106/inventory.json`|冻结的79条采集清单|
|`online-audit-20261106/summary.json`|实时核验进度、合格/排除清单及每条指标|
|`online-audit-20261106/<回合>/report.json`|完整核验结果；contact.jpg为采样图|
|`sac-preflight-20261106-v3/report.json`|实际12000步初始化、真实8帧输入、更新及公共策略入口回读预检|
|`sac-pipeline-20261106/status.json`|等待核验/训练/完成/失败状态|
|`sac-pipeline-20261106/sac-training.log`|正式SAC终端日志|
|`sac-v4-bc12000-20261106/`|正式首轮训练配置、数据划分、metrics、checkpoint、report（训练开始后创建）|
|`visual-reward-labels-20261106/`|人工阶段标注，独立于原始数据和replay|

```bash
cd /home/operator/Workspace/vla/hil-serl
cat runs/luoshi_hil/insertion-v4/experiments/online-audit-20261106/summary.json
cat runs/luoshi_hil/insertion-v4/experiments/sac-pipeline-20261106/status.json
# 正式训练启动后：
tail -f runs/luoshi_hil/insertion-v4/experiments/sac-pipeline-20261106/sac-training.log
```

SSD上原回合路径可能是指向大硬盘的链接，读取旧数据必须保持 `/media/operator/Data` 挂载。新实验小文件、模型仍写SSD。不复制原图，不创建第二个replay，不删除失败回合。

## 3. BC视觉编码器的事实核对

当前BC的 `Policy` 调用图像编码器时设置 `stop_gradient=True`；预训练ResNet的 `pre_pooling` 输出也停止梯度。因此BC用了视觉特征，但两路图像编码器（包括图像池化/瓶颈部分）没有随动作MSE更新；状态投影与动作网络有更新。

实际比对本次长训5500与12000步：`encoder_scene` 与 `encoder_wrist_left` 最大参数差均为0；状态 `Dense_0` 最大差约0.26064、`LayerNorm_0` 约0.29228。不能把“视觉消融有效”解释成“视觉编码器参数训练过”。

本轮用户选择的是视觉奖励分类器训练，而非解冻policy视觉主干。SAC继续沿用原仓库的冻结预训练主干方式；critic的图像池化/特征投影可由critic loss更新，actor保留独立的BC图像编码器，critic不会悄悄改掉actor视觉特征。

## 4. 模块与训练方法

- `luoshi_env/sac_agent.py`：复用原仓库 `SACAgent` 的双Q、actor、temperature损失、优化器与target网络。仅适配BC兼容网络/输入、参数初始化和独立actor/critic编码器。
- `luoshi_env/sac_data.py`：冻结commit SHA、按回合分集、完整历史恢复、采样配额。
- `scripts/luoshi_train_sac.py`：离线训练、日志、checkpoint、验证及恢复检查。
- `luoshi_env/policies.py`：新增SAC模型构建分派，原公共 `--policy checkpoint` 能加载新结构；未自动部署。
- `luoshi_env/visual_reward.py`：阶段区间检查、先插入后离开的奖励状态机；目前只离线实现，未替换采集奖励。
- `scripts/luoshi_reward_annotate.py/.html`：本机历史回放标注入口。
- `scripts/luoshi_train_visual_reward.py`：复用原仓库 `create_classifier`，训练视觉物理状态分类器，按回合分训练/验证/测试。

继承12000步的状态归一化、双路128×128、8帧历史、6维动作和相机/机器人契约。完整回合包含policy/human/hold的连续历史，之后才选择人工片段，不能直接把稀疏intervention池拼成8帧。保留现有动作速度和控制范围；没有改动xcore或实时控制参数。

BC MSE没有训练方差头。SAC复制BC动作均值与特征，重置未训练的方差头为初始高斯标准差0.05；这不是速度/位移上限，不改变argmax动作。critic与temperature是新建网络/优化器，不能把BC优化器直接当SAC resume。初始化检查必须验证相同真实观测下argmax动作差≤1e-6。

## 5. 本轮训练参数与含义

|参数|本轮值|作用|
|---|---:|---|
|critic-only warmup|500 updates|先训练Q，保持BC actor不变，避免随机Q立即拉偏策略|
|联合SAC更新|1500 updates|actor、双Q、temperature共同更新；本轮是2000步离线试验，不是已验证最优步数|
|batch size|16|适应8帧双相机的显存/计算成本|
|采样|1:1|一半成功demo+人工接管，一半完整online replay；两池可含同一接管transition，这是显式加权，不是统计重复回合|
|actor学习率|1e-5|相对BC的小步策略更新|
|critic学习率|3e-4|学习稀疏终局回报|
|temperature学习率|1e-5|调整熵温度|
|初始temperature|0.01|SAC熵项系数；不是reward阈值|
|discount|0.995|20Hz下约200步/10秒折扣尺度；终局奖励在长回合前段仍很稀疏|
|target tau|0.005|目标网络软更新速度|
|初始探索标准差|0.05|初始化BC未训练的高斯方差头；确定性rollout取mode|
|checkpoint间隔|250 updates|保存完整参数、优化器、随机数状态并检查恢复|
|奖励|末步成功1，失败0|来自已确认的人工完整插拔标签；不使用尚未训练的视觉分类器|

原BC的65训练/15验证/15测试分组与commit SHA保留。新增online按结果分层约80%训练、20%验证，完整回合隔离，固定seed43。只有3条失败，独立失败泛化证据不足。旧demo test不用于调参；online验证TD只是诊断，不能当实机成功率。

完整online进入离线SAC，而不是把所有policy步拿去监督模仿。人工采样池含demo和首次接管之后的人工步；预设r后退动作不放进人工专家池，但它的实际执行transition仍可作为off-policy replay。失败回合里的人工步是离策略经验，不会被自动当成BC正确标签。

这是已收集数据上的SAC预训练试验。纯离线SAC可能产生分布外Q高估，2000步并不保证超过BC。后续比较Q/TD数值、动作漂移、演示保持，再由现场少量HIL rollout验证，记录自主完成、接管次数/时长、异常停止。当前未实现运行中actor自动订阅learner最新权重；本轮保持“训练完一个版本→显式加载→采集→再训练”的版本边界。

## 6. 历史人工奖励SAC入口（本轮不执行）

以下命令只支持人工终局奖励，保留用于代码复现，不是用户确认后的本轮入口。本轮需先完成视觉奖励验证，再接入带模型哈希和逐步奖励的冻结清单；该衔接尚未完成。不要执行以下命令启动本轮正式训练，也不要把BC checkpoint传给旧 `--algorithm sac --resume`。

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-session.env
luoshi_sac_run="$LUOSHI_DATA_ROOT/experiments/sac-v4-bc12000-$(date +%Y%m%d-%H%M%S)"
bash scripts/luoshi_python.sh -u -B scripts/luoshi_train_sac.py \
  --bc-checkpoint "$LUOSHI_DATA_ROOT/experiments/bc-v4-history8-to30000-20261103-175642/checkpoints/step_00012000" \
  --audit "$LUOSHI_DATA_ROOT/experiments/online-audit-20261106/summary.json" \
  --buffers "$LUOSHI_REPLAY_DIR" --output "$luoshi_sac_run" \
  --warmup 500 --updates 1500 --batch-size 16 --checkpoint-period 250 \
  --actor-lr 1e-5 --critic-lr 3e-4 --discount 0.995 --initial-std 0.05
```

`report.status=passed`表示训练与恢复检查通过，不表示自主插拔通过。不因最后一个checkpoint步数最大就自动选它部署。预检目录中2步的checkpoint只验证程序，禁止当正式策略使用。

## 7. 给视觉分类器补什么标签

不需要重新采集。现有y/f只告诉整回合是否完成，不能自动提供插入发生的时刻。开始尚未插入与最后拔出可能画面相似，因此不能把所有成功回合的尾帧简单训练成“成功=1”，否则开始就可能被误判成功。

先给12条已有回合做试验标注，每条各选一段能确认已插入、另一段已完全离开接口的稳定画面（约10–30帧）。这是本项目首轮按回合分训练/验证/测试的最小试验约定，不是原仓库要求，不能据此声称足够部署。后续应扩展到更多位置、遮挡、接触边界与失败情况；不确定片段不标。

- 正类 `inserted`：从视觉和现场知识能确认已插入的区间。
- 负类 `clear`：已完全离开接口，包括起始未插入或最后已拔出。它表示物理状态，单独出现不能发成功奖励。
- 训练后的逻辑：连续识别插入 → 记住本回合曾插入 → 连续识别完全离开 → 发一次成功奖励。概率不确定时不累计连续帧。
- 视觉不能证明电气连通；若任务要求电气连通，需要另接真实信号。

本机标注入口：[打开回放标注](http://127.0.0.1:39204/)。下拉选回合，播放/拖动进度/输入步号，设起点终点，选标签，添加片段，最后保存。保存为独立JSON，不改原回合、y/f或replay。审核完成的回合会陆续出现，点击刷新可更新。暂未替用户标注任何真实样本。

### 如何确认标注已经保存（11-06界面修正）

操作顺序：设起点 → 设终点 → 选状态 → **添加片段** → **保存本回合标注**。只选起止点不会自动添加或保存。

- `未标注`：磁盘没有有效片段；即使存在一个空JSON也不算完成。
- `待保存`：页面列表有修改，还没确认落盘。
- `部分已保存 · N段`：已保存一种状态，仍应补另一种状态。
- `✓ 已保存两种状态 · N段`：两种状态都有已保存片段；只表示标签已落盘，不表示内容已审核正确。
- 下方表格逐段显示中文状态、包含两端的帧区间和帧数，可点“跳到起点”回看。画面上方会显示当前帧是否落在已标片段。
- 保存后页面会重新从服务端读回并核对片段，成功才显示已保存；空列表保存被前后端共同拒绝，未添加的起止点不能直接保存。未保存时切换/刷新会提醒。

本次检查 `online-bc12000-20261105-111037` 的原标注文件为 `ranges: []`，没有已存的片段；未擅自补任何真实标签。界面此前允许空保存并可能显示勾选，现已修正。隔离临时目录的API检查已验证保存回读、拒绝空保存、保留既有片段。

重启入口：

```bash
cd /home/operator/Workspace/vla/hil-serl
bash scripts/luoshi_python.sh -B scripts/luoshi_reward_annotate.py \
  --buffers runs/luoshi_hil/insertion-v4/replay \
  --previous-split runs/luoshi_hil/insertion-v4/experiments/visual-insertion-prepared-20261106-192419/dataset.json \
  --audit runs/luoshi_hil/insertion-v4/experiments/online-audit-20261106/summary.json \
  --output runs/luoshi_hil/insertion-v4/experiments/visual-reward-labels-20261106 \
  --port 39204
```

标注完成后训练（当前没有阶段标签，不要把命令写在文档误认为已经训练）：

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-session.env
luoshi_reward_run="$LUOSHI_DATA_ROOT/experiments/visual-reward-$(date +%Y%m%d-%H%M%S)"
bash scripts/luoshi_python.sh -u -B scripts/luoshi_train_visual_reward.py \
  --annotations "$LUOSHI_DATA_ROOT/experiments/visual-reward-labels-20261106" \
  --buffers "$LUOSHI_REPLAY_DIR" --output "$luoshi_reward_run" \
  --updates 500 --batch-size 32
```

采用原仓库ResNet10+分类头、平衡二分类交叉熵与图像裁剪增强；按episode分集，校准只看validation，test在选模后评估。主干沿用预训练冻结，分类池化/头会训练。0.7不是当前reward值；阈值根据验证数据校准并报告误判/漏判，没有合格阈值就不启用。完整回合状态机还需要影子评估（起始误成功、重复奖励、漏成功、触发时刻）及现场确认，训练脚本不会自动替换人工y/f奖励。

## 8. 检查点与未完成项

- 已通过4项纯逻辑测试：分集与hash、1:1采样、阶段区间、奖励必须先插后拔。
- 已通过9项原BC输入回归测试。
- 已通过1项分类器数值检查：仅使用随机合成图像验证梯度和checkpoint恢复；分类特征/头有更新，预训练主干保持不变。这个测试不是实际插拔分类器训练。
- 真实12000步模型、真实完整历史的预检：actor初始化动作一致；critic-only不动actor；SAC联合更新有非零参数变化；checkpoint完整恢复及公共CheckpointPolicy加载动作一致。具体数值见preflight report。
- JAX新版Array日志序列化兼容已修复，避免训练已完成更新却在写JSON时失败。
- 尚在执行：79条全量原图/反馈/replay核验。正式SAC在视觉分类器与奖励验证完成前不启动。
- 需要人工：视觉阶段标签；未用y/f臆造逐帧标签。
- 尚未执行：新SAC的真机自主成功率测试、视觉奖励状态机整回合影子验证与自动奖励接入、在线actor/learner热更新。

[公共入口](10-27-插接公共入口.md) · [总目录](luoshi-work-index.md)

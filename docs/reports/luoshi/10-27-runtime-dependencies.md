# FR3 runs 误删后：珞石采集依赖恢复与验收

2026-10-27。用户确认删除了 `runs` 下的 FR3 相关目录。本次按**当前珞石右臂采集、接管、存储入口**核对依赖，没有启动机器人运动。

## 需要补什么

| 组件 | 检查结果 | 处理与位置 |
|---|---|---|
| ZED Python 接口 `pyzed 5.5` | 原来放在已删除的 FR3 vendor 内 | 已恢复到 `~/.local/opt/luoshi-runtime/py310/vendor`；与本机 ZED SDK 5.5.0 匹配 |
| SpaceMouse 原生 `libhidapi-hidraw.so.0` | 原来依靠 FR3 deps-root，系统没有安装 | 已从 Ubuntu noble 的 `libhidapi-hidraw0 0.14.0-1build1` 包恢复到 `~/.local/opt/luoshi-runtime/native/ubuntu24-amd64/usr/lib/x86_64-linux-gnu`；包 SHA256 已对照 apt 元数据校验 |
| HID 动态库查找 | 只恢复 Python 包不够，easyhid 要能找到原生符号 | 在用户目录添加正确的 `libhidapi-hidraw.so` 链接；`ar5-runtime.env` 的 `LUOSHI_LIBRARY_PATH` 加入上述 native 库目录 |
| ZED SDK / RealSense / SpaceMouse Python 包 / NumPy / OpenCV | 位于用户 SDK 或 hilserl Conda 环境，未随 FR3 runs 删除 | 原地保留；8 个相关原生库/扩展的 `ldd` 依赖全部可解析 |
| 珞石 xCore SDK | 位于 `xcore`，不依赖 FR3 runtime | 原生导入通过；未改原脚本和 SDK。早期快照中的 280 个非日志文件哈希不变 |
| HIL-SERL replay、视频生成 | 仓库代码和环境仍可用 | 原有珞石 8 条数据重载通过；新合成回合的保存、接管分段、重载及视频生成通过 |
| libfranka / pylibfranka / FR3 原生可执行程序 | 属于旧 FR3 控制链；当前珞石入口不调用 | 当前无需重建。以后恢复 FR3 控制时须单独恢复对应版本的构建产物 |
| FR3 历史数据、checkpoint、标定/阈值报告 | 被删除目录内的文件不能靠安装依赖恢复 | 本次未恢复这些历史产物。扫描到旧 FR3 本机配置中的 33 处引用目标已不存在，均未被当前珞石入口使用 |

当前 `ar5-runtime.env` 已不引用删除的 FR3 路径。`runs/luoshi_hil`、`runs/luoshi_mujoco` 仍存在；这里仅确认目录和所列数据可读，不代表已审计所有历史 checkpoint。

## 这次 HID 错误的原因

`import pyspacemouse` 本身会成功，但 `easyhid` 在找不到 HID 动态库时可能载入 `None`，直到枚举设备才报 `hid_enumerate` 符号不存在。上一轮只检查 Python 导入与相机枚举，遗漏了实际 HID 后端检查。

现在新增 [right_runtime.py](../../../serl_robot_infra/luoshi_env/right_runtime.py) 的原生符号检查；真人采集在启动相机、显示 `s` 提示前执行，不再等操作者开始才发现缺库。新增 [check_luoshi_right_runtime.py](../../../scripts/check_luoshi_right_runtime.py)：默认检查运行时，`--devices` 实际打开、读取、关闭鼠标和两台相机，始终不构造/连接机器人。

## 已完成的检查

产物目录：[right-hid-repair-20261027](../../../runs/luoshi_hil/right-hid-repair-20261027/)。

| 检查 | 结果与证据 |
|---|---|
| HID 与相机同时使用 | [devices-001/report.json](../../../runs/luoshi_hil/right-hid-repair-20261027/devices-001/report.json)：鼠标实际打开，4,998 次非阻塞读取；D405 146 帧、ZED Mini 92 帧，两路 raw 文件全部重读，全部正常关闭 |
| 鼠标运动数据的验证边界 | 检查期间静止，`fresh_axis_packets=0`；此次证明设备可以打开/读取/关闭，没有声称已验证新鲜六轴运动包或实机跟随 |
| 原生依赖闭包 | [native-libraries.json](../../../runs/luoshi_hil/right-hid-repair-20261027/native-libraries.json)：8 项通过，无 `not found` |
| 原有实机数据 | [existing-replay-check.json](../../../runs/luoshi_hil/right-hid-repair-20261027/existing-replay-check.json)：完整 buffer 8 条重载一致，demo / intervention 都为 0，与原截断回合一致 |
| 合成接管/保存回环 | [synthetic-verification/verification.json](../../../runs/luoshi_hil/right-hid-repair-20261027/synthetic-verification/verification.json)：50 条、两段接管共 20 条，真实 HIL-SERL replay 重载通过；生成视频亦通过。不是实机运动验收 |
| 提前失败与离线可用性 | [runtime-tests.log](../../../runs/luoshi_hil/right-hid-repair-20261027/runtime-tests.log)：3 项通过，缺 HID 原生符号时提前拒绝；合成模式不要求 HID |
| 旧路径与受保护代码 | [dependency-audit.json](../../../runs/luoshi_hil/right-hid-repair-20261027/dependency-audit.json)：有效珞石运行时无 FR3 路径；旧 FR3 33 处失效引用保留记录，未伪造历史报告 |

ZED 日志的 `DEPTH_MODE::NONE` / depth pipeline 提示是 INFO：全局 ZED 当前只采 RGB。D405 仍采 RGB 与对齐深度。这条提示不是 HID 启动错误。

## 以后如何自检

```bash
cd /home/operator/Workspace/vla/hil-serl
source configs/local/luoshi-right-collection.env
bash scripts/luoshi_python.sh -B scripts/check_luoshi_right_runtime.py \
  --devices --seconds 3 \
  --output "runs/luoshi_hil/runtime-check-$(date +%Y%m%d-%H%M%S)"
```

该命令只使用鼠标与相机，不能与采集入口同时运行。正常结果为 `status=passed`、`devices.cleanup_confirmed=true`。测试期间可轻动鼠标检查 `fresh_axis_packets`，不会控制机器人。

依赖安装包和清单已独立保留在 `~/.local/opt/luoshi-runtime/`：`py310/wheels`、`py310/installation.json`、`native/packages`、`native/installation.json`。原环境文件备份保存在 Git 忽略的 `configs/local/ar5-runtime.env.before-*`，包含先前路径，不能当成当前有效配置直接恢复。

下一步：使用[采集操作说明](../../1027-luoshi-right-collection.md)第 2 节的命令创建新回合，先做回中、小幅移动、`x` 正常退出检验，再采正式成功 demo。本次没有连接、使能或移动机器人；上轮退出顺序修改仍需真人运动回合验证。

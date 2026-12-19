# 本机 FR3 实时内核安装与试启动

当前进展、已解决项和未解决项见 [FR3 实时调度与网卡延迟排查进展](fr3-latency-progress.md)。

## 2026-10-20：当前系统重新准备 RT 和 NVIDIA 驱动

后续状态：用户已执行安装脚本并重启。实测正在运行 `6.8.1-1015-realtime`，
`/sys/kernel/realtime=1`，用户拥有 realtime 组、rtprio 99 和无限 memlock，
FIFO 80 调度测试通过。NVIDIA `595.99.02` 已加载，CUDA 显存分配、写入、
同步及读回通过。30 秒 cyclictest 最大延迟为 208 μs；60 秒静止 FCI 读取
没有超时或新增网卡 CRC 错误。此结果不代表此前的 100 μs 调度目标已达成，
也不是持续负载下的稳定性认证。完整结果在
`runs/fr3_usb_insert/active-post-rt-check.txt` 指向的目录中。
下面保留的是安装准备记录，其中“待安装”描述不再是当前状态。

本次重新检查时，实际运行的是 `6.17.0-1033-oem`，系统没有安装实时内核；下文 10 月初的成功试启动属于历史记录，不能用于判断当前机器状态。当前 NVIDIA RTX PRO 5000 Blackwell 驱动为 `595.99.02`，Secure Boot 关闭。

已下载并校验 Ubuntu 仓库的 `6.8.1-1015-realtime` 内核、头文件和 `rt-tests` 共八个包。APT 预演为零升级、八个新增、零删除。已用当前安装的 `nvidia-kernel-source-595-open` 源码和目标 RT 头文件编译四个 NVIDIA 开源模块，确认版本均为 `595.99.02`、目标内核均为 `6.8.1-1015-realtime`；没有修改系统驱动或已加载模块。目标内核启用了 `CONFIG_PREEMPT_RT=y`，其 i915/e1000e 模块别名覆盖本机核显和有线网卡的 PCI ID。

**这是待安装的实验性组合，并非已验证的 RT 显卡环境。** NVIDIA 源码的 `preempt_rt_sanity_check` 明确不支持 PREEMPT_RT，本次使用源码提供的 `IGNORE_PREEMPT_RT_PRESENCE=1` 完成编译。编译成功不能证明桌面、CUDA 或控制环路运行正常。[对应版本的 NVIDIA 检查源码](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/595.99.02/kernel-open/conftest.sh)

准备包目录记录在 `runs/fr3_bottle/active-realtime-prepare.txt`。新入口为 `scripts/install_fr3_realtime_gpu.py`，默认只校验；其安装模式锁定当前 OEM 内核版本，并调用基础安装器。不要单独运行下文历史命令中的基础安装器，其原始 OEM 版本属于旧系统。

当前代理进程具有 `NoNewPrivs=1`，不能通过 sudo 获得管理员权限，因此系统安装尚未执行。用户在本机普通终端运行：

```bash
sudo bash /home/operator/Workspace/vla/hil-serl/runs/fr3_bottle/rt-prepare-20261020-1792476304094211964/install.sh
```

脚本校验包和模块哈希、保留现有 OEM 内核及 NVIDIA 驱动，将 `6.17.0-1033-oem` 固定为默认启动项并显示十秒菜单，只为下一次启动选择 RT + NVIDIA 试用项。它还为 `wzcwang` 配置 realtime 组、实时调度和锁页权限。脚本不会重启或发送机器人命令；只有输出 `installed-awaiting-reboot` 才代表安装完成。保存工作后由用户重启。若 RT 试启动失败，再次启动应回到 OEM 默认项，也可在菜单手动选择 OEM。

显卡集成的备份位于 `/var/backups/hilserl-rt-gpu-20261020`。需要撤销时，先回到 OEM，再运行：

```bash
sudo /usr/bin/python3 /home/operator/Workspace/vla/hil-serl/scripts/install_fr3_realtime_gpu.py --rollback
```

这会撤销本次 RT 显卡模块、initramfs hook 和独立试启动项，保留 RT 包及 OEM 默认项。若包安装阶段失败，先读取安装器打印的审计文件；不要盲目重复安装或清理。后续升级 NVIDIA 用户态驱动时，必须同步重新编译 RT 模块。

重启后先检查 `/sys/kernel/realtime`、运行内核、`nvidia-smi`、CUDA、实时权限和调度延迟，再检查静止状态下的 FCI 反馈和网卡 CRC 增量。之前原网线复测仍新增 254 个 CRC 错误，实时内核对这项问题的效果尚未验证，不能预先判定故障已消失。六方向执行器已改为在 `--execute` 时使用 libfranka 的 `kEnforce` 实时检查；规划和只读检查仍允许在普通内核运行。

## 调度延迟的可恢复对照测试

2026-10-07 开始将调度延迟与网络往返延迟分开排查，不安装 ROS，不调整项目的 100 μs 调度候选门槛或运动执行器的 2 ms 反馈周期限制。ROS 不是当前 libfranka C++ 执行器的依赖。

`scripts/fr3_latency_probe.py` 默认只检查；显式 `--run` 才需要管理员权限，执行原状态、临时 PM QoS=0、恢复原状态三组，每组默认 600 秒。PM QoS 请求在中间组全程持有，关闭描述符即释放，不修改启动参数、网卡、IRQ、持久电源配置或机器人参数。该请求是系统范围的 CPU 唤醒延迟约束，不等于把调度延迟保证为 0。[内核 PM QoS 接口](https://docs.kernel.org/power/pm_qos_interface.html)

```bash
# 机械臂保持停止；接口通过部署参数传入。输出目录必须位于 runs/ 且为空。
/usr/bin/python3 scripts/fr3_latency_probe.py --inspect --cpu 6 --interface "$FR3_ROBOT_INTERFACE"
sudo /usr/bin/python3 scripts/fr3_latency_probe.py --run --cpu 6 --duration 600 \
    --interface "$FR3_ROBOT_INTERFACE" --output runs/fr3_bottle/qos-comparison
```

测试线程固定 CPU 6、FIFO 80、1 ms 周期并锁页；监控进程避开测试 CPU，cyclictest 的 `--default-system` 防止它自行增加电源管理约束。共享独占锁避免多个本项目探针同时运行。输出包括各组原始直方图、最大值、p99.9/p99.99、超过 100/2000 μs 的次数、CPU idle 累计值、governor/EPP、IRQ 快照和温度。这里的 2000 μs 计数仍是**调度唤醒延迟**，不是 FCI 反馈周期。

可用 Ctrl+C 或在本次输出目录创建 `STOP` 文件提前结束；程序先停止采样子进程，再释放 PM QoS。提前结束会记录 cancelled，不会标记对照完成。读取 `status.json` 查看阶段，读取最终 `summary.json` 判断是否完成以及是否达到候选门槛；命令正常完成不意味着测试通过。

温度监控仅允许 `coretemp` / `k10temp` 的 `temp1_input`，不遍历固件 thermal zone、不读取 Dell SMM/WMI 温度或风扇。Dell SMM 读取本身可能造成短暂停顿，因此旧版全量温度采样的首轮已提前停止、保留并标记为受监控干扰，不能作为正式 A/B/A 结果。此发现不能单独解释历史上的所有尖峰。[Dell SMM 驱动限制](https://docs.kernel.org/hwmon/dell-smm-hwmon.html)

正式对照记录在 [qos-aba-coretemp](../runs/fr3_bottle/latency-investigation-20261007/qos-aba-coretemp/)。这组只覆盖当时的桌面负载；即使通过，也仍需相机/计算负载和独立 FCI 控制链路验证。官方 `communication_test` 包含机器人运动及碰撞参数调整，不能用作静止网络诊断。

### 本轮 30 分钟实测结果

三组各 600 秒，均约 60 万次唤醒，完整 [原始报告](../runs/fr3_bottle/latency-investigation-20261007/qos-aba-coretemp/summary.json) 和 [温度、休眠计数汇总](../runs/fr3_bottle/latency-investigation-20261007/qos_comparison.json) 已保存。

| 条件 | 最大延迟 | p99.9 | p99.99 | >100 μs 次数 | >2 ms 次数 |
| --- | --- | --- | --- | --- | --- |
| 原状态 A1 | 5577 μs | 168 μs | 192 μs | 66910 | 26 |
| PM QoS=0 B | 6318 μs | 4 μs | 9 μs | 32 | 27 |
| 恢复原状态 A2 | 6086 μs | 118 μs | 152 μs | 1612 | 13 |

PM QoS 组显著改善普通唤醒延迟，但没有消除毫秒级长停顿，三组均未通过 100 μs 候选门槛。A1 与 A2 自身也有差异，不能把每个样本变化都归因于同一设置。PM QoS 组 CPU 温度最高 76°C，A1 最高 55°C；因此不将零延迟请求直接设为永久配置。请求结束后已释放，网卡、IRQ 和持久设置保持原值。

### 长停顿归因

`scripts/fr3_timerlat_probe.py` 使用内核已有的 timerlat，不需要安装 ROS 或实际 rtla 二进制。默认仅检查，`--run` 才采样；FIFO 95 的内核工作线程与 FIFO 80 cyclictest 结果不能直接等同。独占锁防止本项目探针重叠，结束或异常退出后回读恢复 tracefs 配置。原 trace 文本提前归档，内核缓冲内容无法原样写回。

默认关闭调用栈采集。`--capture-stack` 会在**每次 IRQ** 中保存调用栈，而非只在超过阈值时保存；该开销计入 IRQ 和线程延迟，必须用无栈采集对照核实归因。[Linux 6.8 实现](https://raw.githubusercontent.com/torvalds/linux/v6.8/kernel/trace/trace_osnoise.c)

首次带栈抓取观察到 3.863 ms 线程延迟，其中 IRQ 到达延迟仅 255 ns，local_timer IRQ 用时 3.860 ms。被中断的 GNOME Shell 位于 NVIDIA 调用链，且前后 SMI 计数未增加；由于栈采集开销混杂，**该记录不能证明 NVIDIA 或 SMI 是长停顿根因**。保留 [trace](../runs/fr3_bottle/latency-investigation-20261007/timerlat-qos0-2000us/capture_trace.txt) 与 [SMI 计数](../runs/fr3_bottle/latency-investigation-20261007/timerlat_smi_counts.json)，继续无栈采集复测。

## 双 D405、1.05 kg 后的调度复测

2026-10-07 用户再次要求 10° / 5 cm 动作，先对原执行 CPU 6 做两次 30 秒、FIFO 80、1 kHz 调度复测：

| 电源模式 | 最大调度延迟 | 项目候选 100 μs 检查 |
| --- | --- | --- |
| balanced，无相机采集/编译 | 139 μs | 未通过 |
| `powerprofilesctl launch` 临时 performance，无相机采集/编译 | 351 μs | 未通过 |

见[本轮汇总](../runs/fr3_tabletop_pick/motion-10deg-50mm-20261007T143506Z/summary.json)。两次短时采样不能证明性能模式通常更差，也不能单独解释之前的 FCI 周期异常。100 μs 是本项目候选诊断门槛，不是 Franka 官方限值；本轮没有调整门槛。临时模式随诊断命令退出释放，之后读回为 balanced；未修改内核、持久电源配置、CPU/IRQ 设置或机器人参数。本轮没有发送运动命令。

更新：2026-10-07。10 月 5 日完成实时内核安装，首次 RT 试启动出现画面残影，随后为 RT 单独构建并安装同版本 NVIDIA 开源模块。10 月 7 日本机已运行 `6.8.1-1015-realtime`，实时标志为 `1`，当前进程实时优先级为 `99`、锁页内存无限制，`nvidia-smi` 查询成功。显示体验、调度延迟、D405 和 FCI 控制链路仍须验收。

## 本机检查结果

| 项目 | 实测 |
| --- | --- |
| 操作系统 | Ubuntu 24.04.5 LTS |
| 当前内核 | 6.8.1-1015-realtime，`/sys/kernel/realtime=1` |
| 已安装 RT 内核 | 6.8.1-1015-realtime，安装包版本 6.8.1-1015.16；配置为 `CONFIG_PREEMPT_RT=y` |
| 用户实时权限 | 已加入 realtime 组；当前进程 `rtprio=99`、`memlock=unlimited`；安装时新 PAM 会话的 soft/hard 限制也已核对 |
| libfranka | 0.20.5；FCI 只读连接已成功 |
| GPU | RTX PRO 5000 Blackwell；当前 RT 下 `nvidia-smi` 可读取驱动 595.91.07；显示体验、CUDA 与实时调度共存仍待验收 |
| 核显 | Intel Arrow Lake-U；RT 的 i915 模块包含本机 PCI ID `8086:7d67`，实际显示待试启动 |
| 机器人有线网口 | 当前使用 e1000e；RT 的 e1000e 模块包含本机 PCI ID `8086:550c`，实际联网待试启动 |
| Secure Boot | disabled |
| 引导菜单 | 已显式固定原 6.17.0-1032-oem 为默认项；GRUB 显示菜单并等待 10 秒 |
| Ubuntu Pro | 客户端已安装，尚未关联订阅 |

Franka 的程序运动要求 PREEMPT_RT 与实时优先级，不能以只读接收线程成功代替这两项验收。[Franka 实时内核要求](https://frankarobotics.github.io/docs/doc/libfranka/docs/real_time_kernel.html)

NVIDIA 595.91.07 的本地构建检查明确拒绝 PREEMPT_RT；官方 Franka 文档也没有承诺 NVIDIA 的 RT 支持。首次按 CPU/核显方案试启动时，核显没有检测到已连接的显示输出，桌面实际使用了固件备用显示驱动。此次显示修复使用 `IGNORE_PREEMPT_RT_PRESENCE=1` 构建同版本开源 NVIDIA 模块，属于实验性适配；编译通过不能证明显示、CUDA 或实时调度兼容，机器人运动仍须独立验收。[NVIDIA 构建检查](https://raw.githubusercontent.com/NVIDIA/open-gpu-kernel-modules/595.91.07/kernel-open/conftest.sh)

## 已完成的安装

安装器为 `scripts/install_fr3_realtime.py`。默认只检查；本次经用户授权后由系统管理员验证执行 `--apply`。安装前刷新了 APT 索引、模拟并锁定依赖版本，实际结果为 **0 升级、8 新增、0 删除**：

- `linux-image-6.8.1-1015-realtime`、`linux-modules-6.8.1-1015-realtime`、`linux-modules-extra-6.8.1-1015-realtime`。
- `linux-realtime-headers-6.8.1-1015`、`linux-headers-6.8.1-1015-realtime`。
- `linux-image-realtime`、`linux-headers-realtime`。
- `rt-tests` 2.5-1，提供 `/usr/bin/cyclictest`。

除 `rt-tests` 外，上述软件包版本均为 **6.8.1-1015.16**，来自本机 Noble updates/universe 软件源。本次没有访问 Ubuntu Pro 账户。

安装前后完整软件包快照已比对，所有原有软件包版本保持不变，包括 OEM 内核和 NVIDIA 驱动。RT 镜像、initramfs 和内核配置已核对，生成的 GRUB 配置通过语法检查，OEM 与 RT 的常规启动条目均存在。专用设置文件为：

- `/etc/default/grub.d/zz-hilserl-fr3-realtime.cfg`：使用菜单 ID 固定原 OEM 默认项，显示 10 秒菜单。
- `/etc/security/limits.d/99-hilserl-fr3-realtime.conf`：对 realtime 组设置 soft/hard `rtprio=99`、`memlock=unlimited`。

原引导文件备份、软件包快照、每步日志与[完整安装审计](../runs/fr3_bottle/realtime-install-20261005T084338Z-31d4e0/installation.json)保存在 Git 忽略的 `runs/fr3_bottle/realtime-install-20261005T084338Z-31d4e0/`。本次安装器的 6 项检查测试已通过；这些检查不能代替 RT 启动后的硬件验收。

6.8 与当前 OEM 内核存在较大版本差异。已安装 RT 模块包含本机网卡和核显的 PCI ID，但显示、网络、Wi-Fi 和相机是否正常仍须试启动验证。

若 6.8 在新硬件上无法正常试启动，回到原 OEM 内核，再评估较新的 RT 内核。Ubuntu 的官方文档提供 24.04 HWE RT 路线；本机当前未显示该软件包候选，是否能取得对应包需要账户/软件源层面的进一步核对。[Ubuntu HWE RT 说明](https://ubuntu.com/pro-client/docs/en/docs/howtoguides/enable_realtime_kernel/)

## 显示残影诊断与修复试启动

17:06 的 RT 启动日志显示 NVIDIA 模块未加载，`simpledrm` 接管了固件帧缓冲，i915 报告 `Cannot find any crtc or sizes`。桌面报告硬件加速不可用；随后 `simple-framebuffer` 多次报告 `swiotlb buffer is full`，单次映射包括 32 MiB、约 1.3 MiB 和 5.8 MiB。这是显示刷新失败的直接证据，与用户报告的鼠标拖影和整屏残影吻合。没有据此判定鼠标或显示器损坏。

修复候选沿用本机 `/usr/src/nvidia-595.91.07` 源码，使用 gcc-13 和已安装 RT headers 构建四个开源模块：`nvidia`、`nvidia-modeset`、`nvidia-drm`、`nvidia-uvm`。版本均为 595.91.07，vermagic 均匹配 6.8.1-1015-realtime；不升级桌面驱动或 CUDA 软件包。

安装器与模块、构建日志和此前 RT 日志保存在 Git 忽略的 `runs/fr3_bottle/rt-display-repair/`。安装器只写入 RT 的 `updates/hilserl-nvidia/`，并通过限定 RT 版本的 initramfs hook 提前加载 NVIDIA 显示模块。独立顶层 GRUB 项名称为 **Ubuntu RT NVIDIA display trial (6.8.1-1015-realtime)**，带 `nvidia_drm.modeset=1 nvidia_drm.fbdev=1`。原 OEM 仍为默认项。

安装验证包括模块哈希、版本及目标内核、initramfs 中的模块、GRUB 语法，以及 OEM 镜像、原 NVIDIA 核心模块和默认启动配置的哈希。成功后会生成 [installation.json](../runs/fr3_bottle/rt-display-repair/installation.json)。原 RT initramfs 与 GRUB 配置备份位于 `/var/backups/hilserl-rt-display-20261005/`；安装失败会自动恢复。需要撤销时，在已恢复的 OEM 系统执行：

```bash
sudo /usr/bin/python3 runs/fr3_bottle/rt-display-repair/install.py --rollback
```

修复安装阶段没有自动重启或操作机器人。10 月 7 日已读取到 RT 下正常的实时标志、权限和 NVIDIA 查询结果；鼠标移动、窗口拖动及残影是否消失仍需现场观察。出现黑屏、残影或卡死时返回 OEM。即使桌面正常，也要继续完成下文实时延迟、D405 和 FCI 验收。

## 用户手动试启动

当前已进入 RT 内核；以下步骤保留供后续试启动和返回时使用。

1. 保存当前工作，停止 Desk 中的机器人任务；由用户安排重启。
2. 显示修复安装成功后，在 GRUB 顶层菜单选择 **Ubuntu RT NVIDIA display trial (6.8.1-1015-realtime)**。不作选择会继续进入原 OEM 内核。
3. 登录后在新终端执行：

   ```bash
   uname -r
   cat /sys/kernel/realtime
   ulimit -r
   ulimit -l
   ```

   预期依次为 `6.8.1-1015-realtime`、`1`、`99`、`unlimited`。当前已经运行的桌面进程仍继承旧权限；安装完成不等于这些进程已经获得实时调度权限。
4. 移动鼠标、拖动窗口确认画面正常，运行 `nvidia-smi` 检查显卡。返回本任务，报告已进入 RT 内核和显示结果，再继续下面的只读和调度验收。显示失败时按本文末尾的返回步骤处理。

## RT 试启动后的验证顺序

1. 确认 `/sys/kernel/realtime` 的内容为 `1`，记录 `uname -r`、内核配置和 `ulimit -r`，确认当前用户已具备 realtime 权限。
2. 确认核显/本地控制台可用；检查有线接口与机器人配置、e1000e 驱动、D405 USB 连接；重新执行相机取帧和 FCI 只读检查。
3. 对实际任务使用的 CPU 核进行实时调度和延迟测试，保存 `cyclictest` 结果；再在预计负载下测试。较小的调度延迟只是前置证据，不单独证明 1 kHz 机器人通信可靠。
4. 在实际操作者现场、末端负载和安全配置已核对后，使用强制实时检查的执行器逐段验证控制链路，记录丢包/控制成功率和停止行为。先验证空走，再夹持空瓶。

专用只读工具使用 `RealtimeConfig::kIgnore` 读取接收线程；实时运动执行器必须使用 `kEnforce`。本阶段工具不包含运动、夹爪开合、homing、自动错误恢复或机器人负载设置接口。

## 返回当前工作环境

如果 RT 内核的显示、网络、USB 或调度验证失败，停止试验，重新在 GRUB 选择 **6.17.0-1032-oem**。确认桌面、NVIDIA 与原 Python 环境恢复正常，再分析失败日志。不要在实时链路未通过时绕过检查运行机械臂运动。

首次瓶子任务不依赖 GPU 训练。后续 HIL-SERL 需要 GPU 与真机控制同时运行时，再单独决定是否验证本机 NVIDIA/RT 共存，或使用独立实时控制主机。

## 2026-10-07 执行验收记录

已重新构建只读工具并连续采集 60 组 640×480、15 FPS RGB-D；两个流的帧序号、时间戳均递增。快照可见瓶子与夹爪，对齐深度整幅有效比例为 71.63%，透明瓶身仍有深度空洞。当前 Python SDK 能枚举 D405，Python 连续流尚未验证。

新增可重复执行的诊断命令：

```bash
"$HILSERL_PYTHON" scripts/fr3_bottle.py rt-check --cpu 6 --duration 30 --load-label desktop-no-build
```

使用 FIFO/80、1 ms 周期、单线程、指定 CPU、锁页内存和 `--default-system`。每次将命令、内核/权限、原始 cyclictest JSON、输出和判断保存到新的 `runs/fr3_bottle/rt-check-*/` 目录。该命令不调整系统电源管理；默认候选最大延迟 100 μs 是本工具的诊断门槛，并非 Franka 官方验收值。

| 30 秒测试 | 周期数 | 最大调度延迟 | 报告 |
| --- | --- | --- | --- |
| CPU 2，桌面加本次 C++ 编译/离线测试 | 29990 | 5897 μs | [report.json](../runs/fr3_bottle/rt-check-20261007T074059Z-e6bd45/report.json) |
| CPU 2，桌面，无编译 | 29995 | 5339 μs | [report.json](../runs/fr3_bottle/rt-check-20261007T074200Z-97e20c/report.json) |
| CPU 6，桌面，无编译，开始时有短时离线测试 | 30000 | 195 μs | [report.json](../runs/fr3_bottle/rt-check-20261007T074249Z-a0f44f/report.json) |

CPU 2 当前有 USB xHCI 和 Wi-Fi IRQ，CPU 6 的这次诊断较好；短时差异不足以证明尖峰根因或最终选核。实测 CPU 2/6 使用 `intel_pstate`、`powersave`；CPU 2 有 C1/C2/C3 idle states。`/dev/cpu_dma_latency` 仅 root 可写，本轮没有调整这些设置。后续应在可恢复的配置下验证电源管理、CPU/IRQ 分配，并对实际控制 CPU 做更长时间及相机负载下的检查；195 μs 结果也不能代替 1 kHz FCI 控制/停止验收。

随后从本机有线网口找到候选 Control 对端，通过临时 `FR3_ROBOT_HOST` 完成 FCI 只读复验；机械臂 Idle、无当前错误，夹爪读取成功。[完整报告](../runs/fr3_bottle/preflight-20261007T074538Z-67b8dc/preflight.json)包含末端 0.73 kg、外部负载 0 kg，重心/惯量与此前默认记录相同。用户已报告残影消失；D405/支架/线缆负载目前仅为“假设已计入”，实测配置没有支持这一假设，仍须与现场安装核对，再逐点重新记录完整负载快照。本轮未发送运动、夹爪或负载设置命令。实时执行器仍待实现及逐段真机验收。

# FR3 实时调度与网卡延迟排查进展

更新时间：2026-10-07 23:45（Asia/Shanghai）

## 当前结论

延迟问题尚未完全解决。临时 PM QoS=0 已把大部分常见调度延迟降到个位数微秒，但没有消除约 5～6 ms 的偶发尖峰。因此暂时不能恢复机械臂运动测试，也不能把 PM QoS=0 直接设成长期配置。

ROS 不在本轮方案中。当前控制程序直接使用 libfranka；本机已经运行 PREEMPT_RT 内核，接下来继续处理主机调度和专用网卡延迟。

## 已解决或已确认

| 项目 | 当前结果 | 状态 |
| --- | --- | --- |
| 实时内核 | `6.8.1-1015-realtime`，实时标志为 `1` | 已完成 |
| 实时权限 | `rtprio=99`，锁页内存 unlimited | 已完成 |
| libfranka 控制优先级 | 真正的控制线程使用本机最高 FIFO 99；FIFO 80 只是前置诊断条件 | 已确认 |
| ROS 依赖 | 当前 C++ / libfranka 控制链路不需要 ROS | 已确认 |
| 深度休眠对照 | PM QoS=0 会阻止 CPU 6 进入 C2/C3，并显著降低普通唤醒延迟 | 已确认 |
| 测量程序干扰 | 已移除 Dell SMM/WMI 温度读取，只保留 `coretemp` / `k10temp`；旧受干扰数据不作为正式结论 | 已修正 |
| timerlat 栈采集干扰 | Linux 6.8 在每次 timerlat IRQ 保存栈，开销会计入延迟；默认已关闭，只能显式启用 | 已修正 |
| SMI 线索 | 两次 10 分钟前后对照中 CPU 6 的 SMI 计数均未增加 | 暂无 SMI 证据 |
| 恢复机制 | PM QoS、tracefs、网卡中断合并探针均有独占锁、STOP、异常恢复和回读验证 | 已实现 |

## 已完成的 30 分钟 PM QoS A/B/A 对照

三组各运行 600 秒、约 60 万次 1 kHz 唤醒。完整结果见 [summary.json](../runs/fr3_bottle/latency-investigation-20261007/qos-aba-coretemp/summary.json) 和 [qos_comparison.json](../runs/fr3_bottle/latency-investigation-20261007/qos_comparison.json)。

| 条件 | 最大延迟 | p99.9 | p99.99 | 超过 100 μs | 超过 2 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原状态 A1 | 5577 μs | 168 μs | 192 μs | 66910 | 26 |
| PM QoS=0 | 6318 μs | 4 μs | 9 μs | 32 | 27 |
| 恢复原状态 A2 | 6086 μs | 118 μs | 152 μs | 1612 | 13 |

PM QoS=0 对常见延迟有效，但对毫秒级尖峰无效。它还让 CPU 温度最高升到 76°C，而原状态 A1 最高为 55°C，所以不把零延迟请求设成永久策略。三组结束后请求已释放，未修改启动参数、网卡、IRQ 或持久电源配置。

## 长尖峰归因进展

第一次 timerlat 抓到 3.863 ms 延迟，但该次启用了每次 IRQ 保存调用栈，测量开销与结果混在一起。NVIDIA 调用栈只表示中断发生时正在执行该路径，不能证明 NVIDIA 驱动阻塞了 3.86 ms。原始证据保留在 [capture_trace.txt](../runs/fr3_bottle/latency-investigation-20261007/timerlat-qos0-2000us/capture_trace.txt)。

关闭栈采集、保持 PM QoS=0 后，FIFO 95 的 timerlat 连续运行 600 秒，没有出现超过 2 ms 的延迟；保留缓冲区中最大线程延迟为 8.508 μs，SMI 计数无变化。结果见 [report.json](../runs/fr3_bottle/latency-investigation-20261007/timerlat-qos0-2000us-nostack/report.json)。这不能直接替代 FIFO 80 用户态 cyclictest，因为内核线程和用户态唤醒路径不同。

截至本文更新时间，CPU 6 上的无栈 FIFO 80 timerlat 对照仍在运行，最多 600 秒；它使用临时 PM QoS=0，结束或异常退出后会自动释放并恢复 tracefs。当前没有连接机器人或发送运动命令。

## 已实现但尚未执行的诊断

| 工具 | 用途 | 验证状态 |
| --- | --- | --- |
| `scripts/fr3_latency_probe.py` | 原状态 / PM QoS / 恢复状态调度对照 | 17 项离线测试；正式实验已完成 |
| `scripts/fr3_timerlat_probe.py` | 区分 IRQ 延迟和线程调度延迟，可选择 FIFO 优先级 | 29 项离线测试；FIFO 95 正式实验已完成，FIFO 80 进行中 |
| `scripts/fr3_cyclic_trace.py` | 直接捕获 FIFO 80 cyclictest 超过 2 ms 时的定时器、IRQ 和调度事件 | 19 项离线测试；尚未执行真机主机采集 |
| `scripts/fr3_network_latency_probe.py` | `rx-usecs 3 → 0 → 3` 网卡中断合并 A/B/A，并统计 ICMP RTT | 13 项离线测试；尚未修改网卡或发起正式对照 |

## 仍未解决

1. 约 5～6 ms 的偶发调度尖峰根因尚未定位。现有证据不能认定 NVIDIA、GNOME、音频线程或 SMI 是根因。
2. FIFO 80 cyclictest 和无栈 timerlat 的结果不一致，仍需直接抓取 FIFO 80 用户态线程的超限现场。
3. CPU 6 只有线程绑核，没有从桌面进程、普通任务和设备 IRQ 中完全隔离。
4. 机器人专用网卡仍保持 EEE enabled-active、e1000e `rx-usecs=3`；尚未完成中断合并、EEE 和真实 RTT 的单变量对照。
5. 尚未在相机采集、视觉计算或训练负载下进行 10～30 分钟验收。
6. 尚未用实际 libfranka FIFO 99 控制链路验证反馈周期；调度测试里的“超过 2 ms”不是历史 FCI 反馈周期的同一指标。
7. 10° / 5 cm 机械臂移动测试仍未执行。当前延迟验收没有通过，不应绕过现有门槛开始运动。

## 下一步顺序

1. 完成当前无栈 FIFO 80 timerlat 对照并确认 PM QoS、tracefs 已恢复。
2. 运行 `fr3_cyclic_trace.py`，直接保存一次 FIFO 80 用户态超过 2 ms 的调度现场。
3. 根据 trace 只调整一个变量：优先考虑控制核任务隔离；不先停音频或桌面服务。
4. 保持主机条件固定，运行网卡 `rx-usecs 3 → 0 → 3` RTT 对照；确认收益后再单独测试 EEE。EEE 切换会重置链路，只能在所有 FCI 连接停止时进行。
5. 完成空闲、双 D405 / ZED 采集、视觉计算三种负载下的长时间复测。
6. 主机和网络验收通过后，再恢复分段 5 cm / 10° 空载运动测试，最后进入瓶子抓取。

更完整的安装、历史测试和恢复说明见 [fr3-bottle-realtime.md](fr3-bottle-realtime.md)。

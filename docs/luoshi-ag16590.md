# 大寰 AG-160-95-W-S 接入说明

2026-10-25 用户更正现场型号为 **AG-160-95-W-S**，当前配置、校验与模型标识已更新。文件名保留以兼容历史链接。此前的 AG-165-90 是旧信息，不再作为现场型号使用。

查阅的
[大寰官方 AG 产品页](https://en.dh-robotics.com/product/ag)和
[AG Modbus-RTU V2.6 操作手册](https://www.dh-robotics.com/wp-content/uploads/2022/12/AG%E7%B3%BB%E5%88%97-%E6%93%8D%E4%BD%9C%E8%AF%B4%E6%98%8E%E4%B9%A6MODBUS-%E7%89%88V2.6-%E5%A4%A7%E5%AF%B0%E6%9C%BA%E5%99%A8%E4%BA%BA.pdf)
列出的对应型号是 AG-160-95、AG-105-145。本实现支持该已核实的 **AG V2.6 协议**；W-S 后缀对应的现场接线、固件和实际协议仍需核对并记录依据。不会用型号中的数字推断实测开度、力或标定。

仿真已接入厂家 AG95 系列 CAD，来源、固定关节预持假设与实测差距见 [CAD/相机报告](reports/luoshi/cad-cameras-20261025/02-cad-cameras.md)。CAD 可用不代表串口和夹持已验收。

实现位于 [`gripper.py`](../serl_robot_infra/luoshi_env/gripper.py)。目前可直接使用主机串口的 Modbus RTU；若夹爪接在珞石末端 RS485，需要另外核实控制器透传/网关接口，不能把机器人地址当作串口使用。

## 协议与反馈

官方 V2.6 表 2.2/2.3 及 2.3.3 节给出初始化、力设置、位置目标、初始化状态、夹持状态、实际位置和 IO 模式寄存器。实现使用功能码 03/06，核验 CRC、从站地址、功能码、长度及写回显；异常/超时不自动重试。

- 位置原始值是 0–1000 的设备位置比例，不是毫米。
- 力参数是 20–100% 的设置值，没有在本驱动中伪装成牛顿或实测接触力。
- 夹持状态可区分运动、到位、夹住和掉落；写入目标被确认不表示运动完成。
- 此手册将 `0x0102` 标为保留，未提供可验证的速度控制寄存器。本驱动拒绝速度设置，反馈 `speed_valid=false`。
- 初始化会运动，必须单独调用；准备/读取、退出都不会自动初始化、松爪或保存 flash。

## 配置

将每侧配置分别放在忽略的 `configs/local/` 中。下面只是字段示例，`protocol_verified=false` 会在连接前被拒绝；开闭目标及力设置也须按实际物体核对。

```json
{
  "model": "AG-160-95-W-S",
  "protocol_profile": "dh-ag-modbus-v2.6",
  "protocol_verified": false,
  "verification_reference": "",
  "transport": {
    "kind": "serial_rtu",
    "port_env": "LUOSHI_LEFT_GRIPPER_PORT",
    "slave_id": 1,
    "baudrate": 115200,
    "parity": "N",
    "stopbits": 1,
    "timeout_s": 0.15
  },
  "force_pct": 20,
  "open_position_raw": 900,
  "close_position_raw": 100,
  "width_calibration": null
}
```

串口驱动依赖已有环境中的 `pyserial`；模块导入和实例化不打开串口。两侧若位于同一物理 RS485 总线，必须使用不同从站 ID 和单一总线所有者串行请求；当前直接串口类每个实例绑定一个从站，不能各开一个实例抢占同一串口。双臂 backend 尚未实现这个总线复用器，会在准备前拒绝相同物理串口（含符号链接别名），不同从站号也不能绕过检查。

`width_calibration` 可以填入 `id`、递增的 `position_raw` 列表及对应的 `width_m` 列表，按实际反馈位置进行分段线性插值；不外推。应覆盖所用夹指、机构状态和工作区域。自适应包络夹持时电机位置未必唯一决定实际指尖间距，标定值只是指定夹指/运动模式下的估计，不替代直接测距。
没有有效标定、超出标定区间或尚未初始化时，`width_m=null`、`width_valid=false`；上层模型必须明确处理缺失值，不能补成“实测 0 mm”。

## API 和控制循环边界

```python
from luoshi_env.gripper import AG16095

gripper = AG16095(config)
try:
    state = gripper.connect()  # 只连接/读取，不运动；prepare() 为同义入口
    state = gripper.read_state()
    # gripper.initialize()    # 显式回零，会运动；full=True 会重新标定
    # receipt = gripper.command('close')  # 显式动作；也支持 'open'
finally:
    gripper.close()  # 只关闭通信，不会松爪或声称停止夹爪
```

`read_state()` 返回实际位置、目标位置、夹持/初始化状态、力设置、开度估计/有效性和时间戳。
`received_monotonic_ns` 对应实际状态寄存器组读取完成；`completed_monotonic_ns` 还包含随后设置值读取，不可用后者掩盖前者的年龄。
`command()` 返回 `register_acknowledged=true` 与 `completion_confirmed=false`；物理结果必须检查后续新反馈。
丢失动作回执后状态不确定，本实例锁存错误，拒绝自动重发和后续开合，需现场检查后新建会话。

通信为同步且有超时，每次状态读取包含多个寄存器事务；应在采集工作线程/进程执行，不能放进机器人 ServoJ 循环。
上层需限定待执行开合请求为一个，机械臂停稳后再派发，并记录请求、回执、后续反馈及失败。
没有已核实的夹爪停止指令，本驱动不会编造 `stop()` 或通过自动松爪实现“停止”。

双臂 backend 已实现上述异步队列和状态记录：仅 READY 接受 `i` 初始化、`c` 闭合、`o` 打开；初始化在请求时、派发前和底层 API 都拒绝正在运动/初始化的设备。CLI 不重复初始化已经初始化的设备，`full=True` 只用于独立的现场重新标定程序。写入 ACK 后，后台仍保持 busy，直到收到更新的实际反馈、确认开始变化或原本已在该目标、并达到目标/夹住且连续停稳。默认完成等待上限为 `operation_timeout_s=10` 秒，停稳窗口为 `completion_settle_s=0.06` 秒，位置容差为 `position_tolerance_raw=5`；现场应按已核对的设备反馈周期验证这些值，不通过放宽超时掩盖通信错误。

退出时先发布停止意图并取消尚未派发的请求，再等待机械臂和全部采集工作线程关闭。已经认领派发的串口操作可能完成，若没有完成反馈则记为 `interrupted`，关闭通信不能证明夹爪停止。请求、ACK、完成/失败/中断时间保存在回合外 `operator-events-*.json`，开始回合时还保存事件快照。操作流程及恢复边界见 [双臂运行手册](luoshi-ar5-runbook.md)。

## 离线验证与现场待验

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=serl_robot_infra \
  "$HOME/miniforge3/envs/hilserl/bin/python" \
  -m unittest discover -s tests -p 'test_luoshi_gripper.py' -v
```

测试使用寄存器替身和分片串口字节流，覆盖无动作准备、型号协议拒绝、实际反馈标定、状态异常、初始化、动作回执、CRC/地址/功能码/长度/回显、超时和禁止自动重试。
未连接真实夹爪。现场仍需核对精确型号/协议版本、接线与从站设置、开闭方向、实际力设置、夹持/掉落反馈，以及标定在自适应运动下的有效范围。

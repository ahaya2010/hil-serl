# SpaceMouse 六轴输入与 AR 机械臂联动

仓库位于 `../PySpaceMouse`，来源 https://github.com/JakubAndrysek/PySpaceMouse 。
本次克隆提交：`46fa35a49124de0c07b97f087bcde5818caa6e8e`。
已在 `xcore` Conda 环境以 editable 模式安装，版本 `2.1.1.dev11`，依赖 `hidapi 0.15.0`。
上游仓库保持原样；联动适配在 `spacemouse_teleop.py`。

## 直接交互

```bash
conda activate xcore
cd /home/operator/x.shu/workspace/robot/xcore/xcore
# 在其他机器重建环境时再执行：python -m pip install -e ./PySpaceMouse
python scripts/spacemouse_teleop.py --mode list
python scripts/spacemouse_teleop.py --mode monitor
```

`monitor` 默认持续显示六轴值、按键列表和运动数据年龄，Ctrl+C 退出。短时采样加 `--seconds 15`。
输出中的六轴顺序为 `x y z roll pitch yaw`，是归一化操纵量，不是 m/rad。
必须看到实际报告计数增长，才能确认无线鼠标数据已经到达；只识别出接收器不等于鼠标在线。

当前接收器为 `256f:c652`，六轴接口 `/dev/hidraw0`；另四个 HID 节点不是四只鼠标。
脚本按 HID usage page=1、usage=8 选取六轴接口。路径发生变化时会重新枚举。
多只鼠标时用 `--device /dev/hidrawN` 指定。Linux 使用 hidraw 后端，不分离内核驱动。
当前用户已有设备 ACL 读写权限，不需要 sudo。

当前上游接收器配置的索引 0 名称为 MENU，其余按键在启动时打印。
先单独运行 monitor，实际按键确认哪个索引从 0 变为 1；设备具体型号可能与通用接收器按键表不同。

## 机械臂检查与联动

先选择一臂，检查连接、七轴静止状态、软限位、模型位姿与实际法兰的一致性、FK→IK 连续性及逆解耗时：

```bash
python scripts/spacemouse_teleop.py --mode check --arm left
```

该命令连接并断开所选机械臂，不调用上电、模式设置或运动接口。运行前需结束其他控制会话；SDK 连接不是被动旁路监控。
左臂默认 `ROKAE_HOST_UNSET`，右臂 `ROKAE_HOST_UNSET`，本机 `ROKAE_HOST_UNSET`，可以通过 `--robot-ip`、`--local-ip` 覆盖。

实际联动示例（只在所选臂及 TCP 参数确定后执行）：

```bash
python scripts/spacemouse_teleop.py --mode teleop --arm left --execute --button 0
```

先回中并松开使能按钮，再按住该按钮操作。松开按钮会调用 `stopMove()` 和 `stopServoJoint()`；
重新按下时需要鼠标回中，并在机械臂静止后从实际位置重新开始。Ctrl+C 或异常退出会停止控制并请求下电，清理错误会明确报告。
连续 250 ms 没有真实输入报告时会撤销使能；非零运动输入过期直接终止。无线鼠标在静止时可能不发报告，超时后需要松开再按下。

默认按 HID_Z_UP 右手约定，鼠标 X 向右、Y 远离操作者、Z 向上。映射到基坐标系 X/Y/Z；
首次须从 monitor 确认各方向，必要时用 `--mouse-yaw-deg 90`（或其他角度）改变鼠标到控制坐标系的水平朝向。

| 参数 | 默认值 | 含义 |
|---|---:|---|
| `--frame` | `base` | `base` 固定基座方向；`tool` 随 TCP 朝向变化 |
| `--linear-speed` | `0.02` | 平移向量范数上限 m/s |
| `--angular-speed` | `10` | 角速度向量范数上限 deg/s |
| `--deadzone` | `0.08` | 六轴输入死区 |
| `--max-distance` | `0.1` | 相对本次连接起点 TCP 的最大平移距离 m |
| `--max-angle` | `45` | 相对本次连接起点的最大旋转角度 deg |
| `--tcp-xyz` | `0 0 0` | TCP 在法兰坐标系中的位置 m |
| `--tcp-rpy-deg` | `0 0 0` | TCP 在法兰坐标系中的 Rx/Ry/Rz，deg |

TCP 参数为零时控制法兰原点。夹爪 TCP 偏置应显式填写；本脚本不自动读取或修改控制器的工具/工件配置。
例如工具沿法兰 Z 方向伸出 0.15 m，可加 `--tcp-xyz 0 0 0.15 --frame tool`。
旋转以 TCP 为中心，非零工具偏置下会自动计算对应法兰位移。

## 控制实现与验证范围

输入线程以约 1 ms 轮询 HID，复制最新状态；控制循环每 20 ms 使用最新输入。
输入经死区、合速度限幅、笛卡尔加速度限制后生成 TCP 相对增量。
姿态通过旋转矩阵复合，不逐项累加欧拉角。再转为法兰目标，经 AR `Model_1_7.calcIk` 得到七轴目标，以 ServoJ 下发。
固定每次使能起点的臂角和构型；检查逆解软限位、关节速度/加速度与实际跟踪误差，拒绝跳变目标。
循环查询和逆解超期时停止，不跳帧或突发补发。SDK 原生调用若阻塞，Python 不能保证硬实时停止延迟。
250 ms 输入检查也受此限制；这里没有实现硬件级安全功能或双臂避碰。

SDK 的 `Frame.pos` 与 `Frame.trans/rpy` 不会自动同步。脚本使用 SDK utility 转换，并同时填写两套表示。
仅在 check 通过且周期预算允许时适合继续实机验证，不能把离线测试视为实机跟随验证。

```bash
python -m unittest discover -s tests -p test_spacemouse_teleop.py -v
```

测试覆盖基座/工具坐标系、TCP 中心、速度范数、陈旧输入、按键重新使能、逆解跳变拒绝、时序超限以及清理失败路径。
其中本地 SDK 测试只构造位姿对象，不连接机械臂。

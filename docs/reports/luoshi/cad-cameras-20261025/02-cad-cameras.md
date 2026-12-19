# 阶段 2：官方夹爪 CAD 与实际三相机拓扑

2026-10-25。用户更正现场型号为 **AG-160-95-W-S**；两侧手眼相机为 **RealSense D405**，全局 **ZED Mini 固定在双臂连接件上方**。偏移/朝向尚未测量，用户同意先使用候选值。

## 模型来源与替换

| 部件 | 官方来源 | 固定版本 |
|---|---|---|
| AG95 / AG-160-95 系列夹爪 | [DH-Robotics/dh_gripper_ros](https://github.com/DH-Robotics/dh_gripper_ros/tree/f59f9c2f4bc8eb116448b1d798791424bf64e337/dh_robotics_ag95_gripper) | `f59f9c2f4bc8eb116448b1d798791424bf64e337` |
| D405 | [RealSense ROS description](https://github.com/realsenseai/realsense-ros/tree/7a87097c499e3b0b69518d54a8e7a9ac1924e87c/realsense2_description) | `7a87097c499e3b0b69518d54a8e7a9ac1924e87c` |
| ZED Mini | [Stereolabs ROS description](https://github.com/stereolabs/zed-ros2-description/tree/22468247c1653d08a1e213809f3e9ce76291487d) | `22468247c1653d08a1e213809f3e9ce76291487d` |

下载 URL、每个文件大小与 SHA-256 在 [peripherals_source.json](../../../../serl_robot_infra/luoshi_sim/assets/peripherals_source.json)。12 个模型/URDF/许可证文件保留于 `serl_robot_infra/luoshi_sim/assets/cache/peripherals/`；缓存不进 Git，`python scripts/fetch_luoshi_assets.py` 可校验并重建。AG 包声明 BSD，两个相机源包为 Apache-2.0，许可证/包声明一并保留。

原来的夹爪盒体与两根长方体夹指已移除。现在使用厂家外壳、曲柄、连杆、近端与末端指节网格，按官方 URDF 与 mimic 系数组装。每个 link 独立凸包碰撞，避免用整体凸包填死两指之间的空隙。排除了厂家独立演示场景中的 100 kg 基座及 0.85 m 台架；实际夹爪 links 质量合计约 0.9894 kg。

当前仍是**预持任务**：指关节固定于 0.56 rad，插头与夹爪固定，不是完整闭链自适应抓取动力学。TCP 暂取法兰前 205 mm，实际 W-S 接口、夹指/软垫、装夹长度、线缆、负载与 TCP 需要现场测量。官网列出的系列为 [AG-160-95](https://www.dh-robotics.com/product/ag)，不能用数字后缀推断现场接线。当前配置与校验已改为 AG-160-95-W-S，旧类名 `AG16590` 仅作导入兼容别名，旧型号配置不再通过当前校验；历史报告保留原文并标记为旧版本。

## 相机安装与策略图像

所有候选参数在 [sensor_rig.json](../../../../serl_robot_infra/luoshi_sim/assets/sensor_rig.json)，进入数据/checkpoint 身份校验。

| 相机 | 安装候选值 | 策略输入 |
|---|---|---|
| 左 D405 | 相对夹爪基座光心 `[0.08,-0.07,0.11] m`，朝向局部 `[0,0,0.24] m` | `left_wrist` |
| 右 D405 | 同样安装关系，跟随右腕运动 | `right_wrist` |
| ZED Mini | 世界光心 `[0,0.10,1.50] m`，比轴心高 20 cm，位于连接件前上方；朝向桌面母口 | `scene`，固定不跟随手臂 |

相机外壳使用官方网格；支架暂为明确标注的简单碰撞几何。D405 原始采集配置为 640×480，ZED 左目为 1280×720；仿真分别按 4:3 / 16:9 画幅渲染，再整幅缩至 128×128，避免先用方形虚拟相机改变视野。为效率渲染分辨率是 256×192 / 320×180，不冒充原生传感器像素质量。

候选垂直视角 D405 58°、ZED Mini 57°参考官方资料，但不是现场内参标定；所选分辨率的真实焦距/裁切需要从 SDK 读取。D405 标称近距离工作范围约 7–50 cm，当前左腕看孔口约 18.6 cm，处于该范围内。[D405 官方说明](https://www.realsenseai.com/products/stereo-depth-camera-d405/)，[ZED Mini 官方参数](https://docs.stereolabs.com/docs/products/cameras/zed/specifications)。

策略只输入 RGB 与状态；ZED 实机采集当前关闭 depth，只用 rectified LEFT RGB。MuJoCo 没有模拟双目匹配、深度噪声、失效像素、镜头畸变或曝光同步，不能把其渲染当成真实深度验收。`overview` / `closeup` 是录像镜头，明确不进入策略输入。

## 检查结果

- AR5 仍为 14 个运动自由度；CAD 夹爪固定关节没有意外加入未控制 DOF。两腕相机 parent 对应各自夹爪，全局相机固定于 world；手臂运动后全局位置/姿态逐值不变。
- seed 200 的分割渲染：左腕母口 3,681 像素、公头 261 像素；ZED 母口 205、公头 9 像素（按上述渲染分辨率计）。通过真实可见像素检查，不只做目标投影检查。
- 右臂停放时右腕任务可见像素为 0。当前桌面任务只有左臂主动，这不等于右腕相机安装失败；双臂持物任务另有构型检查，不能假定停放相机也能对准工位。
- 扩大初始分布后的 530 个计划 seeds 均通过 reset IK；20 个专家回合与碰壁/超时反例通过。原双臂持物环境也重新通过模型、场景和专家检查，见 [dual-check](dual-check/README.md)。
- [rig-approach.json](../../../../runs/luoshi_mujoco/cad-cameras-20261025/rig-approach.json) 保存安装、可见性与接近门限证据；[01-physics.md](01-physics.md) 保存桌面物理检查。

查看：[全景](../../../../runs/luoshi_mujoco/cad-cameras-20261025/overview.png) · [夹爪近景](../../../../runs/luoshi_mujoco/cad-cameras-20261025/gripper-closeup.png) · [左腕策略图像](../../../../runs/luoshi_mujoco/cad-cameras-20261025/left_wrist-policy.png) · [ZED 策略图像](../../../../runs/luoshi_mujoco/cad-cameras-20261025/scene-policy.png)。

## 顺手补齐的采集缺项

检查发现实机帧原先未保存内参。现已在原采集线程内保存所用流的 SDK 型号、序列号、内参：D405 同时保留 native depth / color 内参及 depth→color 外参，记录落盘 depth 已对齐 color；ZED 保存 rectified LEFT 内参，与原始畸变参数区分。元数据通过既有 `camera_extra` journal 路径保留，两个采集源码进入契约哈希。这是软件补齐，尚未连接设备验证；需要 D1 读取实际三台设备再确认数值。[RealSense API](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/pyrs_frame.cpp)，[ZED 标定 API](https://docs.stereolabs.com/docs/development/zed-sdk/modules/camera/camera-calibration)。

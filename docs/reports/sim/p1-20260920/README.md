# P1 FR3 物理场景验收

2026-09-20：**P1 通过**。范围为可渲染、可操纵、具有接触响应的 FR3
预夹持物理场景；不表示 P2 策略契约或仿真 RL 闭环已经完成。

| 验收项 | 结果 |
| --- | --- |
| 模型 | Menagerie `franka_fr3`，固定提交 `822c2d8f877dd166c5b7d3c9f7e3c3b6589473b7`；40 个文件 SHA-256 校验通过 |
| 控制 | 七个力矩执行器替换位置伺服；笛卡尔阻抗、重力/Coriolis 补偿、零空间、参考/力矩/变化率限幅 |
| 六轴动作 | xyz 平移与 xyz 转动的小幅正向响应均通过 |
| 自由空间阶跃 | 1 mm X 目标，最终位移约 1.024 mm |
| 开放孔腔 | 对准后尖端进入孔口下约 14.98 mm，接触峰值 0 N |
| 孔口阻挡 | 横向偏置 14 mm 后下压，尖端停在孔口，峰值 7.28 N |
| 孔内侧壁 | 插入后横推，尖端停在约 0.501 mm 径向位移，峰值 4.38 N |
| 稳定性 | 1000 个策略步、50,000 个物理子步，含双路视觉观测，无 NaN/数值告警；约 11.95 s wall-clock |
| 无头渲染 | 两路 RGB 128×128 观测和 640×480 输出，通过 |
| 窗口 | GLFW 被动 viewer 实际打开，5 秒内运行 85 步并关闭；没有真人按键操作证据 |
| 资源回收 | renderer 关闭后重新创建/渲染/关闭 3 次，通过 |
| 回归测试 | 8/8：非法动作、参考/力矩限幅、观测复制、复位、接触方向、过力锁存、复位失败、关闭后拒绝操作 |

证据：[完整验收 JSON](report.json)、[物理测试](tests.log)、
[窗口测试](window-smoke.json)。完整视频、CSV、逐子步参考/力矩/wrench、
模型和配置保存在 `runs/p1/acceptance-final/`；`report.json` 附文件 SHA-256。
`runs/p1/acceptance-001/002` 保留调试过程，不替代最终记录。

## 画面与曲线

![FR3 全局视角](wrist_2.png)

![腕部近景](wrist_1.png)

![自由空间阶跃](free_step.png)

![接触响应](contact_response.png)

视频 `runs/p1/acceptance-final/contact.mp4` 为两视角并排、2 倍仿真速度。
曲线按策略频率取样，表中峰值在所有 1 ms 子步统计，因此可能高于曲线峰值。

## 执行

在仓库根目录、P0 的 `hilserl` 环境运行：

```bash
python scripts/fetch_sim_assets.py
python -m pip install -c environment/constraints-local-candidate.txt -e ./serl_robot_infra
python scripts/verify_sim.py --phase p1 --exp-name nubelax_sim --steps 1000 \
  --render-backend egl --run-dir runs/p1/new-run
python scripts/preview_sim.py --seconds 60
```

窗口按键：W/S、A/D、Q/E 分别对应基坐标 X/Y/Z；I/K、J/L、U/O 对应
三个旋转轴；Esc 退出。每次按键事件只发送一个小幅增量，不承担 P6 的持续按键、
失焦暂停或 replay 接管分流。验收脚本不打开真实设备。

## 候选参数与边界

- 工具是 0.20 kg 简化刚性夹具加 0.012 kg 圆柱 peg，半径 5 mm、长度 20 mm；
  孔内切半径 5.5 mm，由 24 个凸盒组成。无抓取、滑移、线缆或锁止模型。
- 保留 FR3 原始惯量，关节摩擦改为明确的 0.05 Nm 调试候选，接触参数已固定。
  高速下压会触发过力终止；10 N 是检测阈值，不是瞬时力的硬上限。
- 工装坐标系本版与基坐标平行，配置记录平移映射；非单位旋转变换的共用契约
  验收留给 P2。相机位置与视觉遮挡也需在 P2 冻结前复核。
- 19 维观测仅为 P1 渲染/状态接口；reward 始终为零，没有成功判定。
  注册训练 experiment、正式 schema、20-seed 任务验收和 FR3 离线适配均未计为完成。
- MuJoCo 3.3.7，EGL 和 GLFW 均实测。窗口日志有 NV-GLX 扩展提示，但实际
  viewer 正常运行并关闭；不能据此推断与真机时序或动力学一致。

实现与完整使用说明见 `serl_robot_infra/nubelax_sim/README.md`。
原始模型、许可证和 SHA 清单位于 `serl_robot_infra/nubelax_sim/assets/`。
模型来源：[固定版本 Menagerie FR3](https://github.com/google-deepmind/mujoco_menagerie/tree/822c2d8f877dd166c5b7d3c9f7e3c3b6589473b7/franka_fr3)。
控制/渲染 API 依据 [MuJoCo 3.3.7 文档](https://mujoco.readthedocs.io/en/3.3.7/python.html)。
实物 FR3 修订和工具配置仍待现场确认。

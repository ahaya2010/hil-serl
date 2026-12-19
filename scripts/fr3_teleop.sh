#!/usr/bin/env bash
# Start the reviewed, local free-space SpaceMouse trial and record every step.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$task_root"
if [[ -z "${FR3_ROBOT_HOST:-}" ]]; then
    if [[ -f configs/local/fr3_usb_host.txt ]]; then
        IFS= read -r FR3_ROBOT_HOST < configs/local/fr3_usb_host.txt
    else
        read -r -p '请输入 FR3 的 IP: ' FR3_ROBOT_HOST
    fi
fi
export FR3_ROBOT_HOST
if [[ -z "$FR3_ROBOT_HOST" ]]; then
    echo '未设置机器人 IP。' >&2
    exit 2
fi
task_duration="${1:-0}"
task_motion_mode="${2:-all}"
task_profile="${3:-free-space-v3}"
if [[ $# -gt 3 || ! "$task_duration" =~ ^[0-9]+$ ]] || ((10#$task_duration > 600)); then
    echo '用法: bash scripts/fr3_teleop.sh [0..600 秒，0=持续运行] [all|translation|rotation] [legacy|free-space-v2|free-space-v3]。' >&2
    exit 2
fi
case "$task_motion_mode" in
    all|translation|rotation) ;;
    *) echo '模式必须为 all、translation（仅平移）或 rotation（仅旋转）。' >&2; exit 2 ;;
esac
case "$task_profile" in
    legacy) task_limits='configs/local/fr3_usb_free_space_limits.json' ;;
    free-space-v2) task_limits='configs/local/fr3_usb_free_space_v2_limits.json' ;;
    free-space-v3) task_limits='configs/local/fr3_usb_free_space_v3_limits.json' ;;
    *) echo '配置必须为 legacy、free-space-v2 或 free-space-v3。' >&2; exit 2 ;;
esac
for task_config in configs/local/fr3_usb_free_space_acquisition.json "$task_limits"; do
    if [[ ! -f "$task_config" ]]; then
        echo "缺少已配置的文件: $task_config" >&2
        exit 2
    fi
done
task_output="$task_root/runs/fr3_usb_insert/teleop-$(date +%Y%m%d-%H%M%S)-$$"
echo '将启动低速空中遥操作：FCI 保持激活；夹爪周围路径保持净空。'
if [[ "$task_profile" != legacy ]]; then
    echo "$task_profile：软件估计力/力矩合量上限 10 N / 3 Nm；仅供空中小范围验收，禁止接触插拔。"
    echo '启动前写入 Franka 0.20.5 示例碰撞参数：各轴常速 10、加减速 20（平移 N，转动/关节 Nm）。退出不恢复旧值。'
else
    echo 'legacy：保留旧 5 N / 1 Nm 软件门槛及机器人原有碰撞参数；新方案请显式选择 free-space-v2。'
fi
echo '低速六轴试用：平移 5 mm/s，旋转 0.005 rad/s；平滑起步，松键保持。'
echo "输入模式: $task_motion_mode（translation 屏蔽旋转；rotation 屏蔽平移）"
if [[ "$task_profile" == free-space-v3 ]]; then
    echo '范围：距起点最多 30 mm、旋转最多 5 度；另受固定空间约束，越界输入保持目标，可反向退回；实测越界停止。'
else
    echo '范围：距起点最多 20 mm、旋转最多 3 度；另受固定空间约束，越界输入保持目标，可反向退回；实测越界停止。'
fi
echo '等待 READY 后，先松开左键，再按住左键并轻推旋钮；松开左键保持。'
echo '右键或 Ctrl-C 结束。机器人急停使用现场急停按钮。'
echo "采集时长: $task_duration 秒（0=持续运行）；数据目录: $task_output"
exec "$task_root/scripts/fr3_usb_python.sh" "$task_root/scripts/record_fr3_usb.py" \
    --config "$task_root/configs/local/fr3_usb_free_space_acquisition.json" \
    --limits "$task_root/$task_limits" \
    --output "$task_output" --seconds "$task_duration" --motion-mode "$task_motion_mode" --execute

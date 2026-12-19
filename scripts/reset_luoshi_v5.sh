#!/usr/bin/env bash
# Manual fixed-pose return, deliberately separate from training episodes.
set -euo pipefail
luoshi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_repo"
source configs/local/luoshi-v5-session.env
luoshi_reset_run="$LUOSHI_DATA_ROOT/resets/manual-fixed-$(date +%Y%m%d-%H%M%S-%N)"
printf '确认USB已拔出且返回路径无障碍；s准备、鼠标回中后r返回固定示教位姿、空格中止、q退出。不写训练buffer。\n'
exec bash scripts/luoshi_python.sh -B scripts/luoshi_session.py reset \
  --config "$LUOSHI_SESSION_CONFIG" --backend live --execute \
  --seconds 120 --compress-raw --output "$luoshi_reset_run" "$@"

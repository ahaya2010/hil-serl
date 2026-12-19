#!/usr/bin/env bash
# Select the arm before acquiring any hardware; s starts each operator phase.
set -euo pipefail
teleop_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$teleop_root"
teleop_arm="${1:-}"
if [[ "$teleop_arm" != left && "$teleop_arm" != right ]]; then
    echo "Usage: bash $0 left|right [--check] [--reset-pose /path/to/target.json] [options]" >&2
    exit 2
fi
shift
source configs/local/luoshi-v5-session.env
source configs/local/ftp1-teleop.env
export LUOSHI_PYTHON="${LUOSHI_PYTHON:-/home/operator/miniforge3/envs/hilserl/bin/python}"
teleop_reset_options=()
if [[ "$teleop_arm" == right ]]; then
    # Confirmed right-arm reset: withdraw 4 cm along current flange -Z,
    # then return to the taught TCP position and orientation.
    teleop_reset_options=(--reset-kind withdraw-then-fixed --withdraw-distance-m .04)
fi
exec bash scripts/luoshi_python.sh -B scripts/luoshi_collect_teleop.py \
    --config "configs/local/ftp1-teleop-${teleop_arm}.json" --arm "$teleop_arm" \
    --data-root "$FTP1_TELEOP_DATA_ROOT" --backend live --execute \
    --preview-camera "wrist_${teleop_arm}" --reset-speed-scale .2 "${teleop_reset_options[@]}" "$@"

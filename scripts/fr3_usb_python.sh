#!/usr/bin/env bash
# Project-scoped libraries; does not change the login shell or global loader.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
task_python="${FR3_PYTHON:-$HOME/miniforge3/envs/hilserl/bin/python}"
task_build="$task_root/runs/fr3_usb_insert"
export PYTHONPATH="$task_build/vendor:$task_root/serl_robot_infra${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$task_build/libfranka-root/usr/lib:$task_build/deps-root/usr/lib/x86_64-linux-gnu:$task_build/deps-root/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ZED_DIR="${ZED_DIR:-$HOME/.local/opt/zed-5.5}"
if [[ -d "$ZED_DIR/lib" ]]; then
    export LD_LIBRARY_PATH="$ZED_DIR/lib:$LD_LIBRARY_PATH"
fi
exec "$task_python" "$@"

#!/usr/bin/env bash
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$task_root/scripts/fr3_usb_python.sh" "$task_root/scripts/franka_b_teleop.py" "$@"

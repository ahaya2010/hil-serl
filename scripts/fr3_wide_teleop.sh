#!/usr/bin/env bash
# Current-TCP workspace launcher; --execute starts motion, default validates offline.
set -euo pipefail
task_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec "$task_root/scripts/fr3_usb_python.sh" "$task_root/scripts/fr3_wide_teleop.py" "$@"

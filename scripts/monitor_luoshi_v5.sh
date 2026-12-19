#!/usr/bin/env bash
# Metadata only: system Python suffices, no CUDA/HID/camera environment needed.
set -euo pipefail
luoshi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_repo"
if [[ $# -eq 0 ]]; then
    if python3 - <<'CHECK'
import json
from urllib.request import urlopen
try:
    with urlopen('http://127.0.0.1:39207/health', timeout=1) as response:
        health = json.load(response)
    if health.get('service') != 'luoshi-dashboard-v1':
        raise ValueError('Different service')
except Exception:
    raise SystemExit(1)
print('看板已运行：')
print('SAC: http://127.0.0.1:39207/training')
print('数据: http://127.0.0.1:39207/data')
CHECK
    then
        exit 0
    fi
fi
exec python3 -B scripts/luoshi_dashboard.py "$@"

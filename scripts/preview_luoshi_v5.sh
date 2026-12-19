#!/usr/bin/env bash
# Persistent camera-only service; safe to run before or between collector sessions.
set -euo pipefail
luoshi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_repo"
source configs/local/luoshi-v5-session.env
exec bash scripts/luoshi_python.sh -B -c 'import os; from luoshi_env.preview_service import ensure_service; state=ensure_service(os.environ["LUOSHI_SESSION_CONFIG"], "wrist_left", 39206, os.environ["LUOSHI_D405_LEFT_SERIAL"]); print("D405 实时预览：http://127.0.0.1:39206/", state)'

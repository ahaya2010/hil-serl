#!/usr/bin/env bash
# Explicit v5 entry: do not inherit a stale v4 replay from another terminal.
set -euo pipefail
luoshi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_repo"
source configs/local/luoshi-v5-session.env
# One Python process reuses session models. Demo mode has no BC/SAC checkpoint.
exec bash scripts/luoshi_python.sh -B scripts/luoshi_collect.py \
  --config "$LUOSHI_SESSION_CONFIG" --data-root "$LUOSHI_DATA_ROOT" \
  --buffers "$LUOSHI_REPLAY_DIR" --backend live --execute \
  --seconds 120 --persistent-capture --compress-raw --preview-camera wrist_left "$@"

#!/usr/bin/env bash
set -euo pipefail
luoshi_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_repo"
source configs/local/luoshi-v5-session.env
luoshi_annotation_buffers="${LUOSHI_V5_ANNOTATION_BUFFERS:-$LUOSHI_REPLAY_DIR}"
luoshi_audit_args=()
if [[ -f "$luoshi_annotation_buffers/online-audit.json" ]]; then
  luoshi_audit_args=(--audit "$luoshi_annotation_buffers/online-audit.json")
fi
exec bash scripts/luoshi_python.sh -B scripts/luoshi_reward_annotate.py \
  --buffers "$luoshi_annotation_buffers" "${luoshi_audit_args[@]}" \
  --output "$LUOSHI_DATA_ROOT/experiments/visual-reward-labels" \
  --dataset-name insertion-v5 --port 39205 "$@"

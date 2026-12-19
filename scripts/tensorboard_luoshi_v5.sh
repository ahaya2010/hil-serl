#!/usr/bin/env bash
set -euo pipefail
luoshi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_root"
source configs/local/luoshi-v5-session.env
luoshi_tb_deps="${LUOSHI_TENSORBOARD_DEPS:-${XDG_DATA_HOME:-$HOME/.local/share}/luoshi-tensorboard/deps}"
if [[ -d "$luoshi_tb_deps" ]]; then
    export PYTHONPATH="$luoshi_tb_deps${PYTHONPATH:+:$PYTHONPATH}"
fi
exec bash scripts/luoshi_python.sh -B scripts/luoshi_tensorboard.py \
  --source "$LUOSHI_DATA_ROOT/experiments" --logdir "$LUOSHI_DATA_ROOT/tensorboard" "$@"

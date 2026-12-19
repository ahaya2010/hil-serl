#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
python -c 'import sys; assert sys.version_info[:2] == (3, 10), "Activate hilserl Python 3.10"'
extra=()
if [[ ${1:-} == --cuda ]]; then
    extra+=("jax[cuda12]==0.6.2")
fi
python -m pip install -r examples/experiments/rokae_force/requirements.txt "${extra[@]}"
python -m pip install --no-deps -e ./serl_launcher -e ./serl_robot_infra
python -m pip check
expected=175745d43d30233eb01b5369465d1c24c11b8ee71ccb734cc1c1bca13e07f57b
source_file=examples/experiments/resnet10_params.pkl
target="$HOME/.serl/resnet10_params.pkl"
printf '%s  %s\n' "$expected" "$source_file" | sha256sum --check -
mkdir -p "$HOME/.serl"
if [[ ! -f "$target" ]]; then
    cp --no-clobber "$source_file" "$target"
fi
printf '%s  %s\n' "$expected" "$target" | sha256sum --check -
PYTHONDONTWRITEBYTECODE=1 python -m pytest -q tests

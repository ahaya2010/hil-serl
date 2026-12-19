#!/usr/bin/env bash
# Validate an already installed local Python 3.10 / Blackwell environment.
set -euo pipefail
repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
export HILSERL_PYTHON="${HILSERL_PYTHON:-$HOME/miniforge3/envs/hilserl/bin/python}"
"$HILSERL_PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 10), sys.version'
env_prefix="$("$HILSERL_PYTHON" -c 'import sys; print(sys.prefix)')"
# Conda supplies hidapi for the legacy SpaceMouse import; no device is opened.
export LD_LIBRARY_PATH="$env_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export JAX_PLATFORMS=cuda
export MUJOCO_GL=egl
export HILSERL_SAC_UPDATES=100
export HILSERL_REVIEW_ROOT="$repo_root/runs/p0/reviews"
export HILSERL_ARTIFACT_ROOT="$repo_root/runs/p0/artifacts"
export PYTHONDONTWRITEBYTECODE=1
"$HILSERL_PYTHON" -m pip check
PYTHONPYCACHEPREFIX="$repo_root/runs/p0/pycache" \
  "$HILSERL_PYTHON" -m compileall -q serl_launcher serl_robot_infra examples scripts
bash scripts/reproduce_stage2.sh

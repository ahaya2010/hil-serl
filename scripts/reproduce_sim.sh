#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec "${HILSERL_PYTHON:-python}" scripts/reproduce_sim.py "$@"

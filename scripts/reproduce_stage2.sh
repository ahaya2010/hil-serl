#!/usr/bin/env bash
set -euo pipefail
umask 022

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
python_bin="${HILSERL_PYTHON:-/opt/conda/envs/hilserl/bin/python}"
review_parent="${HILSERL_REVIEW_ROOT:-$repo_root/docs/reports/stage2}"
artifact_root="${HILSERL_ARTIFACT_ROOT:-$repo_root/docs/reports/stage2/runs}"
mkdir -p "$review_parent"
review_root="$(mktemp -d "$review_parent/recheck-$(date -u +%Y%m%dT%H%M%SZ)-XXXX")"
chmod 755 "$review_root"
export PYTHONDONTWRITEBYTECODE=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MPLBACKEND=Agg
export WANDB_MODE=disabled
unset DISPLAY PYNPUT_BACKEND

printf 'Review directory: %s\n' "$review_root"
printf 'Running protocol and failure tests...\n'
"$python_bin" -B -m unittest discover -s tests -p 'test_stage2.py' -v > "$review_root/unit.log" 2>&1
printf 'Running GPU baseline regression...\n'
"$python_bin" -B scripts/verify_stage1.py --require-gpu \
  --sac-updates "${HILSERL_SAC_UPDATES:-1}" \
  --report "$review_root/baseline.json" > "$review_root/baseline.log" 2>&1
printf 'Running 1000-step actor/learner integration...\n'
"$python_bin" -B scripts/verify_stage2.py --steps 1000 \
  --artifact-root "$artifact_root" \
  --report "$review_root/integration.json" > "$review_root/integration.log" 2>&1
printf 'Auditing source identity, filesystem and artifact checksums...\n'
"$python_bin" -B scripts/audit_stage2.py --integration-report "$review_root/integration.json" \
  --report "$review_root/audit.json"
printf 'PASS. Logs and reports: %s\n' "$review_root"

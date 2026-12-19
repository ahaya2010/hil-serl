#!/usr/bin/env bash
# Hardware-free two-round expert-correction aggregation and independent rollout.
set -euo pipefail
cycle_root="${1:?usage: run_luoshi_cycle.sh RUN_ROOT}"
cycle_dataset="$cycle_root/dataset-final"
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
run_python=(bash scripts/luoshi_python.sh)
if [[ ! -f "$cycle_dataset/manifest.json" ]]; then
    echo "A completed left_cycle dataset-final is required." >&2
    exit 1
fi
"${run_python[@]}" scripts/luoshi_mujoco.py bc --task left_cycle --dataset "$cycle_dataset" \
    --output "$cycle_root/bc-initial" --steps 6000 --eval-episodes 20 > "$cycle_root/bc-initial.log" 2>&1
cycle_checkpoint="$("${run_python[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$cycle_root/bc-initial/report.json")"
correction_args=()
for round in 1 2; do
    cycle_seed=$((5000 + (round-1)*200))
    "${run_python[@]}" scripts/luoshi_mujoco.py corrections --task left_cycle --checkpoint "$cycle_checkpoint" \
        --episodes 32 --seed "$cycle_seed" --spread 1 --output "$cycle_root/corrections-$round" \
        > "$cycle_root/corrections-$round.log" 2>&1
    correction_args+=(--correction-replay "$cycle_root/corrections-$round")
    "${run_python[@]}" scripts/luoshi_mujoco.py bc --task left_cycle --dataset "$cycle_dataset" \
        "${correction_args[@]}" --output "$cycle_root/bc-corrected-$round" --steps 8000 --eval-episodes 20 \
        > "$cycle_root/bc-corrected-$round.log" 2>&1
    cycle_checkpoint="$("${run_python[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$cycle_root/bc-corrected-$round/report.json")"
done
"${run_python[@]}" scripts/luoshi_mujoco.py evaluate --task left_cycle --checkpoint "$cycle_checkpoint" \
    --episodes 40 --seed 8000 --output "$cycle_root/final-independent" > "$cycle_root/final-independent.log" 2>&1
"${run_python[@]}" scripts/luoshi_mujoco.py evaluate --task left_cycle --checkpoint "$cycle_checkpoint" \
    --episodes 20 --seed 6000 --spread 1.25 --output "$cycle_root/final-challenge" > "$cycle_root/final-challenge.log" 2>&1
"${run_python[@]}" scripts/luoshi_mujoco.py bc --task left_cycle --dataset "$cycle_dataset"     --correction-replay "$cycle_root/corrections-1" --correction-replay "$cycle_root/corrections-2"     --cycle-goal-features --output "$cycle_root/bc-goal" --steps 12000 --eval-episodes 20     > "$cycle_root/bc-goal.log" 2>&1
cycle_checkpoint="$("${run_python[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$cycle_root/bc-goal/report.json")"
"${run_python[@]}" scripts/luoshi_mujoco.py corrections --task left_cycle --checkpoint "$cycle_checkpoint"     --episodes 32 --seed 5400 --spread 1 --output "$cycle_root/corrections-3" > "$cycle_root/corrections-3.log" 2>&1
"${run_python[@]}" scripts/luoshi_mujoco.py bc --task left_cycle --dataset "$cycle_dataset"     --correction-replay "$cycle_root/corrections-1" --correction-replay "$cycle_root/corrections-2"     --correction-replay "$cycle_root/corrections-3" --cycle-goal-features --precision-replay     --output "$cycle_root/bc-precision" --steps 16000 --eval-episodes 20 > "$cycle_root/bc-precision.log" 2>&1
"${run_python[@]}" scripts/finalize_luoshi_cycle.py --root "$cycle_root" > "$cycle_root/finalize.log" 2>&1
printf 'Completed: %s\n' "$cycle_root"

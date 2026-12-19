#!/usr/bin/env bash
# Run a new, task-isolated CAD/camera experiment. Never opens physical devices.
set -euo pipefail
run_root="${1:?usage: run_luoshi_expanded.sh OUTPUT_ROOT}"
luoshi_python="${LUOSHI_PYTHON:-python}"
export OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p "$run_root"
for phase in dataset bc hil-round1 hil-round2; do
    if [[ -e "$run_root/$phase" ]]; then
        echo "Refusing to overwrite existing phase: $run_root/$phase" >&2
        exit 1
    fi
done
"$luoshi_python" scripts/fetch_luoshi_assets.py --check-only > "$run_root/assets.log" 2>&1
"$luoshi_python" scripts/verify_luoshi_table72.py --output "$run_root" \
    --report-dir "$run_root/phase-reports" > "$run_root/physics.log" 2>&1
"$luoshi_python" scripts/verify_luoshi_rig.py --output "$run_root" > "$run_root/rig.log" 2>&1
"$luoshi_python" scripts/luoshi_mujoco.py collect --task table72 --episodes 320 \
    --validation-episodes 40 --test-episodes 40 --output "$run_root/dataset" > "$run_root/collect.log" 2>&1
"$luoshi_python" scripts/luoshi_mujoco.py bc --task table72 --dataset "$run_root/dataset" \
    --output "$run_root/bc" --steps 10000 --batch-size 64 --eval-episodes 50 > "$run_root/bc.log" 2>&1
bc_checkpoint="$("$luoshi_python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["best_checkpoint"])' "$run_root/bc/report.json")"
"$luoshi_python" scripts/luoshi_mujoco.py evaluate --task table72 --checkpoint "$bc_checkpoint" \
    --output "$run_root/bc-challenged" --episodes 50 --seed 6000 --spread 2 > "$run_root/bc-challenged.log" 2>&1
"$luoshi_python" scripts/luoshi_mujoco.py hil --task table72 --dataset "$run_root/dataset" \
    --checkpoint "$bc_checkpoint" --output "$run_root/hil-round1" --steps 3000 \
    --episodes 80 --seed 5000 --collection-spread 2 --eval-episodes 50 --challenge-episodes 50 \
    > "$run_root/hil-round1.log" 2>&1
"$luoshi_python" scripts/luoshi_mujoco.py hil --task table72 --dataset "$run_root/dataset" \
    --checkpoint "$bc_checkpoint" --initialize-sac "$run_root/hil-round1/checkpoints/step_00003000" \
    --output "$run_root/hil-round2" --steps 9000 --episodes 60 --seed 5200 \
    --collection-spread 2 --eval-episodes 50 --challenge-episodes 50 > "$run_root/hil-round2.log" 2>&1
"$luoshi_python" scripts/luoshi_mujoco.py evaluate --task table72 \
    --checkpoint "$run_root/hil-round2/checkpoints/step_00009000" \
    --output "$run_root/final-restored" --episodes 50 --seed 7000 > "$run_root/final-restored.log" 2>&1
"$luoshi_python" scripts/rollout_luoshi_staged.py \
    --checkpoint "$run_root/hil-round2/checkpoints/step_00009000" \
    --output "$run_root/staged-sac" > "$run_root/staged-sac.log" 2>&1
"$luoshi_python" scripts/report_luoshi_expanded.py --root "$run_root" > "$run_root/report.log" 2>&1
echo "Completed expanded experiment: $run_root"

#!/usr/bin/env bash
# Simulation only. Use a new directory for each check.
set -euo pipefail
cd "$(dirname "$0")/../../.."
source_root=${1:-runs/validation}
output=${2:-runs/process-check}
entry=examples/experiments/rokae_force/run.sh
mkdir "$output"
args=(--task insert --root "$output/async")
mkdir -p "$output/async/sim/insert"
cp -a "$source_root"/sim/insert/{demo,reward.msgpack,labels} "$output/async/sim/insert/"
"$entry" learn "${args[@]}" --steps 80 --period 40 --batch 16 --wait \
    --updates-per-transition 0.5 > "$output/async/learner.log" 2>&1 &
learner=$!
trap 'kill "$learner" 2>/dev/null || true' EXIT
for i in {1..120}; do
    if [[ -s "$output/async/sim/insert/rlpd/actor.msgpack" ]]; then break; fi
    kill -0 "$learner"
    sleep 1
done
"$entry" actor "${args[@]}" --episodes 36 --seed 7000 --intervention 0.9 > "$output/async/actor.log" 2>&1
wait "$learner"
trap - EXIT
"$entry" learn "${args[@]}" --steps 100 --period 20 --batch 16 --resume > "$output/async/restore.log" 2>&1
"$entry" eval "${args[@]}" --episodes 8 --seed 9000 > "$output/async/eval.log" 2>&1
"$entry" audit "${args[@]}" | tee "$output/async/audit.json"
for task in insert extract; do
    mkdir -p "$output/cycle/sim/$task/rlpd"
    cp "$source_root/sim/$task/rlpd/actor.msgpack" "$output/cycle/sim/$task/rlpd/"
done
"$entry" cycle --root "$output/cycle" --horizon 40 --episodes 100 --seed 20000 | tee "$output/cycle/summary.log"

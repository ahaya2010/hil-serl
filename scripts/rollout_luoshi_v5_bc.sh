#!/usr/bin/env bash
# Continuous user-invoked trials; each waits for s and p. Never retry failed resets.
set -euo pipefail
luoshi_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$luoshi_root"
source configs/local/luoshi-v5-session.env
# Opt-in one-command online training; fixed-checkpoint evaluation remains available.
luoshi_start_learner=false
luoshi_forward_args=()
for luoshi_arg in "$@"; do
    if [[ "$luoshi_arg" == --start-learner ]]; then
        luoshi_start_learner=true
    else
        luoshi_forward_args+=("$luoshi_arg")
    fi
done
set -- "${luoshi_forward_args[@]}"
if "$luoshi_start_learner"; then
    LUOSHI_LEARNER_OUTPUT="$(bash scripts/luoshi_python.sh -B scripts/start_luoshi_v5_sac.py --buffers "$LUOSHI_REPLAY_DIR")"
fi
luoshi_checkpoint="${LUOSHI_BC_CHECKPOINT:-$LUOSHI_DATA_ROOT/experiments/sac-fixedstd0001-alpha001-paired-20261125/learned-bc-mse10/training/checkpoints/step_00002000}"
luoshi_trial_root="${LUOSHI_TRIAL_ROOT:-$LUOSHI_DATA_ROOT}"
luoshi_model_args=(--checkpoint "$luoshi_checkpoint" --policy-sampling deterministic)
luoshi_live_learner=false
if [[ -n "${LUOSHI_LEARNER_OUTPUT:-}" ]]; then
    luoshi_live_learner=true
    luoshi_model_args+=(--learner-output "$LUOSHI_LEARNER_OUTPUT")
fi
for luoshi_arg in "$@"; do
    case "$luoshi_arg" in
        --learner-output|--learner-output=*) luoshi_live_learner=true ;;
    esac
done
if "$luoshi_live_learner"; then
    # Python selects the bootstrap model from ready.json, not the old BC path.
    luoshi_model_args+=(--policy-sampling stochastic)
    printf '在线 SAC：读取 Learner 的模型；每轮准备前接收最新参数，回合内固定；默认随机采样。\n'
else
    if [[ ! -f "$luoshi_checkpoint/metadata.json" ]]; then
        printf 'Checkpoint missing: %s\n' "$luoshi_checkpoint" >&2
        exit 2
    fi
    printf '本批使用：%s\n' "$luoshi_checkpoint"
fi
printf '连续 rollout：每轮仍需 s、p；y 保存并复位后自动进入下一轮准备；f/x 后 r 确认复位、q 退出整个循环。\n'
printf 's 准备，回中后 p 开始策略/计时；c 接触，i 开始插入；y 成功/f 失败/x 截断；鼠标或 t 接管，空格保持。\n'
# One Python process owns the warmed checkpoint for the entire batch.
exec bash scripts/luoshi_python.sh -B scripts/luoshi_session.py record \
  --config "$LUOSHI_SESSION_CONFIG" --backend live --execute \
  --mode online --policy checkpoint "${luoshi_model_args[@]}" \
  --policy-speed-scale 0.2 \
  --evaluation --seconds 120 --persistent-capture --compress-raw --preview-camera wrist_left \
  --reset-after-trial --reset-seconds 15 --continuous \
  --buffers "$LUOSHI_REPLAY_DIR" --output "$luoshi_trial_root" "$@"

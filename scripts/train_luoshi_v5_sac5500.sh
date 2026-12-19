#!/usr/bin/env bash
# Formal visual-reward SAC only; the Python entry validates reward acceptance.
set -euo pipefail
printf '%s\n' '此历史入口固定旧 BC5500，不能初始化新的三层512共享编码器SAC。' '请按 docs/11-24-BC与SAC默认配置对齐及后台停训.md 使用新NLL BC和 scripts/luoshi_train_sac.py。旧checkpoint仍可rollout或显式resume。' >&2
exit 2

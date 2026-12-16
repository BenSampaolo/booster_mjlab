#!/usr/bin/env bash
set -euo pipefail
cd /home/ben/Programming/K1RL/booster_mjlab_goalkeeper
export PYTHONPATH="$PWD/src"
export MUJOCO_GL=disable
export WANDB_MODE=disabled
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
mkdir -p logs
../booster_mjlab/.venv/bin/python -u -m booster_mjlab.scripts.train \
  Mjlab-Goalkeeper-Flat-Booster-K1 \
  --agent.max-iterations 30000 \
  --agent.num-steps-per-env 24 \
  --agent.save-interval 200 \
  --agent.logger tensorboard \
  --agent.run-name fedora_goalkeeper_full \
  2>&1 | tee logs/goalkeeper-full.log

#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/calvin_lerobot}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/train}"
WANDB_PROJECT="${WANDB_PROJECT:-dlhw3-calvin-act}"
WANDB_MODE="${WANDB_MODE:-online}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
TRAIN_STEPS="${TRAIN_STEPS:-100000}"

lerobot-train \
  --config_path=configs/act_calvin_abc.yaml \
  --dataset.root="${DATA_ROOT}/splitABC" \
  --output_dir="${OUTPUT_ROOT}/act_calvin_abc" \
  --num_workers="${NUM_WORKERS}" \
  --batch_size="${BATCH_SIZE}" \
  --steps="${TRAIN_STEPS}" \
  --wandb.project="${WANDB_PROJECT}" \
  --wandb.mode="${WANDB_MODE}" \
  "$@"

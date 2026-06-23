#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${DATA_ROOT:-data/calvin_lerobot}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs}"

python scripts/eval_action_l1.py \
  --config configs/eval_d_action_error.yaml \
  --dataset-root "${DATA_ROOT}/splitD" \
  --model a_only="${OUTPUT_ROOT}/act_calvin_a/checkpoints/last/pretrained_model" \
  --model abc_joint="${OUTPUT_ROOT}/act_calvin_abc/checkpoints/last/pretrained_model" \
  --output-json "${OUTPUT_ROOT}/eval/splitD_action_l1.json" \
  --output-csv "${OUTPUT_ROOT}/eval/splitD_action_l1_batches.csv" \
  "$@"

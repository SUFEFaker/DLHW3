# DLHW3 Task 2

Code for HW3 Task 2. The experiment trains ACT policies on CALVIN environment splits and evaluates zero-shot action prediction on the held-out `splitD`.

Dataset: <https://huggingface.co/datasets/xiaoma26/calvin-lerobot>

## Task

- Train ACT on `splitA`.
- Train the same ACT configuration on merged `splitA + splitB + splitC`.
- Evaluate both checkpoints on unseen `splitD`.
- Report normalized action MAE and training curves.

## Environment

```bash
conda env create -f environment.yml
conda activate dlhw3-lerobot
```

Recommended paths on AutoDL:

```bash
export DATA_ROOT=/root/autodl-tmp/dlhw3_data/calvin_lerobot
export OUTPUT_ROOT=/root/autodl-tmp/dlhw3_data/outputs
export HF_HOME=/root/autodl-tmp/dlhw3_data/hf_cache
export TORCH_HOME=/root/autodl-tmp/dlhw3_data/torch_cache
```

## Data

Convert the four CALVIN splits to LeRobot v3 format and merge A/B/C:

```bash
python scripts/prepare_calvin_data.py \
  --data-root "$DATA_ROOT" \
  --force-merge \
  --remove-old-v21
```

If Hugging Face tree listing is unstable, download exact files first:

```bash
python scripts/download_calvin_direct.py \
  --data-root "$DATA_ROOT" \
  --max-workers 4
```

Expected data layout:

```text
$DATA_ROOT/
  splitA/
  splitB/
  splitC/
  splitD/
  splitABC/
```

## Training

Both runs use the same ACT hyperparameters. Only the training data changes.

```bash
export DATA_ROOT=/root/autodl-tmp/dlhw3_data/calvin_lerobot
export OUTPUT_ROOT=/root/autodl-tmp/dlhw3_data/outputs
export WANDB_MODE=offline
export WANDB_PROJECT=dlhw3-calvin-act

BATCH_SIZE=16 TRAIN_STEPS=100000 bash scripts/train_a.sh
BATCH_SIZE=16 TRAIN_STEPS=100000 bash scripts/train_abc.sh
```

Checkpoints:

```text
$OUTPUT_ROOT/act_calvin_a/checkpoints/last/pretrained_model
$OUTPUT_ROOT/act_calvin_abc/checkpoints/last/pretrained_model
```

## Evaluation

```bash
python scripts/eval_action_l1.py \
  --config configs/eval_d_action_error.yaml \
  --dataset-root "$DATA_ROOT/splitD" \
  --model a_only="$OUTPUT_ROOT/act_calvin_a/checkpoints/last/pretrained_model" \
  --model abc_joint="$OUTPUT_ROOT/act_calvin_abc/checkpoints/last/pretrained_model" \
  --output-json "$OUTPUT_ROOT/eval/splitD_action_l1.json" \
  --output-csv "$OUTPUT_ROOT/eval/splitD_action_l1_batches.csv"
```

Final splitD result:

| Model | Training data | splitD normalized action MAE |
| --- | --- | ---: |
| A-only | splitA | 0.2094 |
| A+B+C | splitABC | 0.1827 |

Relative MAE reduction: 12.8%.

## Figures

Basic plots:

```bash
python scripts/plot_lerobot_metrics.py \
  --a-history path/to/a_only_history.csv \
  --abc-history path/to/abc_joint_history.csv \
  --eval-json "$OUTPUT_ROOT/eval/splitD_action_l1.json" \
  --output-dir "$OUTPUT_ROOT/figures"
```

Additional splitD analysis:

```bash
python scripts/plot_action_error_analysis.py \
  --eval-json "$OUTPUT_ROOT/eval/splitD_action_l1.json" \
  --batch-csv "$OUTPUT_ROOT/eval/splitD_action_l1_batches.csv" \
  --output-dir "$OUTPUT_ROOT/figures" \
  --thresholds 0.12 0.15 0.18 0.20 0.25
```

Upload parsed metrics to SwanLab:

```bash
python scripts/upload_swanlab_metrics.py \
  --log path/to/run_all.log \
  --eval-json "$OUTPUT_ROOT/eval/splitD_action_l1.json" \
  --project dlhw3-calvin-act
```

## Hyperparameters

| Item | Value |
| --- | --- |
| Policy | ACT |
| Backbone | ResNet18 |
| Batch size | 16 |
| Train steps | 100000 |
| Learning rate | 1e-5 |
| Optimizer | AdamW |
| Chunk size | 100 |
| Action steps | 100 |
| KL weight | 10 |
| Seed | 20260613 |

## Main Files

- `configs/act_calvin_a.yaml`: ACT config for `splitA`.
- `configs/act_calvin_abc.yaml`: ACT config for `splitABC`.
- `scripts/prepare_calvin_data.py`: data conversion, key standardization, and split merging.
- `scripts/eval_action_l1.py`: offline normalized action MAE evaluation.
- `scripts/plot_lerobot_metrics.py`: basic training and evaluation plots.
- `scripts/plot_action_error_analysis.py`: extra splitD error analysis figures.
- `scripts/upload_swanlab_metrics.py`: SwanLab upload helper.

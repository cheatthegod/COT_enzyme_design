#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-$ROOT_DIR/model/ProtTeX}"
TRAIN_FILE="${TRAIN_FILE:-$ROOT_DIR/train_data/prottex_smoke_train.jsonl}"
VAL_FILE="${VAL_FILE:-$ROOT_DIR/train_data/prottex_smoke_val.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT_DIR/outputs/prottex_lora_run1}"

MAX_LENGTH="${MAX_LENGTH:-1024}"
NUM_TRAIN_EPOCHS="${NUM_TRAIN_EPOCHS:-3}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-1}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-16}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.03}"
LOGGING_STEPS="${LOGGING_STEPS:-10}"
SAVE_STEPS="${SAVE_STEPS:-100}"
EVAL_STEPS="${EVAL_STEPS:-100}"
SAVE_TOTAL_LIMIT="${SAVE_TOTAL_LIMIT:-2}"
NUM_WORKERS="${NUM_WORKERS:-2}"
SEED="${SEED:-42}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

mkdir -p "$OUTPUT_DIR"

python "$ROOT_DIR/scripts/train_prottex.py" \
  --model_path "$MODEL_PATH" \
  --train_file "$TRAIN_FILE" \
  --val_file "$VAL_FILE" \
  --output_dir "$OUTPUT_DIR" \
  --max_length "$MAX_LENGTH" \
  --num_train_epochs "$NUM_TRAIN_EPOCHS" \
  --per_device_train_batch_size "$TRAIN_BATCH_SIZE" \
  --per_device_eval_batch_size "$EVAL_BATCH_SIZE" \
  --gradient_accumulation_steps "$GRADIENT_ACCUMULATION_STEPS" \
  --learning_rate "$LEARNING_RATE" \
  --weight_decay "$WEIGHT_DECAY" \
  --warmup_ratio "$WARMUP_RATIO" \
  --logging_steps "$LOGGING_STEPS" \
  --save_steps "$SAVE_STEPS" \
  --eval_steps "$EVAL_STEPS" \
  --save_total_limit "$SAVE_TOTAL_LIMIT" \
  --num_workers "$NUM_WORKERS" \
  --seed "$SEED" \
  --torch_dtype "$TORCH_DTYPE" \
  --mixed_precision "$MIXED_PRECISION" \
  --gradient_checkpointing \
  "$@"

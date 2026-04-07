#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

MODEL_PATH="${MODEL_PATH:-$SCRIPT_DIR/base_model}"
LORA_PATH="${LORA_PATH:-$SCRIPT_DIR/lora_wight/lora_weights_1_400000.pth}"
ADAPTER_CHECKPOINT="${ADAPTER_CHECKPOINT:-$SCRIPT_DIR/adapter_weight/adapter_model_and_optimizer_1_400000.pth}"
TRAIN_JSON="${TRAIN_JSON:-$SCRIPT_DIR/QA_data/splits_seed42_val10/train.json}"
VAL_JSON="${VAL_JSON:-$SCRIPT_DIR/QA_data/splits_seed42_val10/val.json}"
PDB_DIR="${PDB_DIR:-$SCRIPT_DIR/pdbs}"
OUTPUT_DIR="${OUTPUT_DIR:-$SCRIPT_DIR/train_outputs/run1}"

DEVICE="${DEVICE:-cuda}"
TORCH_DTYPE="${TORCH_DTYPE:-auto}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_EPOCHS="${NUM_EPOCHS:-2}"
GRAD_ACCUMULATION="${GRAD_ACCUMULATION:-16}"
MAX_TEXT_LENGTH="${MAX_TEXT_LENGTH:-1024}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-512}"
MAX_PROTEIN_LENGTH="${MAX_PROTEIN_LENGTH:-512}"
NUM_WORKERS="${NUM_WORKERS:-4}"
ADAPTER_LR="${ADAPTER_LR:-1e-4}"
LORA_LR="${LORA_LR:-1e-4}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"
EVAL_EVERY_STEPS="${EVAL_EVERY_STEPS:-1000}"

mkdir -p "$OUTPUT_DIR"

python "$SCRIPT_DIR/adapt_train_v.py" \
  --model_path "$MODEL_PATH" \
  --lora_path "$LORA_PATH" \
  --adapter_checkpoint "$ADAPTER_CHECKPOINT" \
  --train_json "$TRAIN_JSON" \
  --val_json "$VAL_JSON" \
  --pdb_dir "$PDB_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --device "$DEVICE" \
  --torch_dtype "$TORCH_DTYPE" \
  --mixed_precision "$MIXED_PRECISION" \
  --batch_size "$BATCH_SIZE" \
  --num_epochs "$NUM_EPOCHS" \
  --gradient_accumulation_steps "$GRAD_ACCUMULATION" \
  --max_text_length "$MAX_TEXT_LENGTH" \
  --max_prompt_length "$MAX_PROMPT_LENGTH" \
  --max_protein_length "$MAX_PROTEIN_LENGTH" \
  --num_workers "$NUM_WORKERS" \
  --adapter_lr "$ADAPTER_LR" \
  --lora_lr "$LORA_LR" \
  --save_every_steps "$SAVE_EVERY_STEPS" \
  --eval_every_steps "$EVAL_EVERY_STEPS" \
  "$@"

#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_PYTHON="${ENV_PYTHON:-/home/ubuntu/miniconda3/envs/pxdesign311cu121/bin/python}"

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Python interpreter not found: ${ENV_PYTHON}" >&2
  exit 1
fi

cd "${ROOT_DIR}"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HOME="${HF_HOME:-${ROOT_DIR}/.hf_home}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${ROOT_DIR}/.hf_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.mplconfig}"

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${MPLCONFIGDIR}"

TEXT_MODEL_NAME="${TEXT_MODEL_NAME:-Qwen/Qwen3-4B-Thinking-2507}"
PROTEIN_MODEL_NAME="${PROTEIN_MODEL_NAME:-esm3_sm_open_v1}"

RUN_ROOT="${RUN_ROOT:-${ROOT_DIR}/runs/local_train}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-${RUN_ROOT}/checkpoints}"
LOG_ROOT="${LOG_ROOT:-${RUN_ROOT}/logs}"
DATASET_CACHE_DIR="${DATASET_CACHE_DIR:-${ROOT_DIR}/.dataset_cache}"
CACHE_DIR="${CACHE_DIR:-${HF_HUB_CACHE}}"

CAFA5_DATASET="${CAFA5_DATASET:-wanglab/cafa5}"
STAGE1_DATASET_NAME="${STAGE1_DATASET_NAME:-bioreason-pro-sft-reasoning-data}"
STAGE2_DATASET_NAME="${STAGE2_DATASET_NAME:-bioreason-pro-sft-reasoning-data}"
REASONING_DATASET_NAME="${REASONING_DATASET_NAME:-bioreason-pro-sft-reasoning-data}"
GO_GPT_PREDICTIONS_COLUMN="${GO_GPT_PREDICTIONS_COLUMN:-go_pred}"
INTERPRO_DATASET_NAME="${INTERPRO_DATASET_NAME:-interpro_metadata}"

GO_OBO_PATH="${GO_OBO_PATH:-${ROOT_DIR}/bioreason2/dataset/go-basic.obo}"
GO_EMBEDDINGS_PATH="${GO_EMBEDDINGS_PATH:-}"
STRUCTURE_DIR="${STRUCTURE_DIR:-}"

if [[ -z "${GO_EMBEDDINGS_PATH}" ]]; then
  echo "GO_EMBEDDINGS_PATH is required." >&2
  exit 1
fi

mkdir -p "${CHECKPOINT_ROOT}" "${LOG_ROOT}" "${DATASET_CACHE_DIR}"

NUM_GPUS="${NUM_GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MAX_LENGTH_TEXT="${MAX_LENGTH_TEXT:-10000}"
MAX_LENGTH_PROTEIN="${MAX_LENGTH_PROTEIN:-2000}"

USE_UNSLOTH="${USE_UNSLOTH:-False}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
STRATEGY="${STRATEGY:-ddp_find_unused_parameters_false}"

BASE_ARGS=(
  train_protein_llm.py
  --cache_dir "${CACHE_DIR}"
  --checkpoint_dir "${CHECKPOINT_ROOT}"
  --log_dir "${LOG_ROOT}"
  --wandb_project "${WANDB_PROJECT:-bioreason-pro-local}"
  --wandb_entity "${WANDB_ENTITY:-local}"
  --text_model_name "${TEXT_MODEL_NAME}"
  --protein_model_name "${PROTEIN_MODEL_NAME}"
  --strategy "${STRATEGY}"
  --use_qlora False
  --use_unsloth "${USE_UNSLOTH}"
  --num_gpus "${NUM_GPUS}"
  --num_nodes 1
  --batch_size "${BATCH_SIZE}"
  --gradient_accumulation_steps "${GRAD_ACCUM}"
  --model_type protein-llm
  --dataset_type cafa5
  --cafa5_dataset "${CAFA5_DATASET}"
  --reasoning_dataset_name "${REASONING_DATASET_NAME}"
  --go_gpt_predictions_column "${GO_GPT_PREDICTIONS_COLUMN}"
  --dataset_cache_dir "${DATASET_CACHE_DIR}"
  --structure_dir "${STRUCTURE_DIR}"
  --val_split_ratio 0.1
  --max_length_protein "${MAX_LENGTH_PROTEIN}"
  --max_length_text "${MAX_LENGTH_TEXT}"
  --lora_rank "${LORA_RANK:-128}"
  --lora_alpha "${LORA_ALPHA:-256}"
  --lora_dropout "${LORA_DROPOUT:-0.05}"
  --protein_model_finetune False
  --protein_embedding_layer "${ESM_LAYER:-37}"
  --go_model_finetune True
  --attn_implementation "${ATTN_IMPL}"
  --go_obo_path "${GO_OBO_PATH}"
  --precomputed_embeddings_path "${GO_EMBEDDINGS_PATH}"
  --go_hidden_dim 512
  --go_num_gat_layers 3
  --go_num_heads 8
  --go_num_reduced_embeddings 200
  --go_embedding_dim 2560
  --unified_go_encoder True
  --return_answer_in_batch False
  --num_workers "${NUM_WORKERS}"
  --weight_decay 0.01
  --seed 23
  --save_top_k 1
  --include_go_defs False
  --interpro_dataset_name "${INTERPRO_DATASET_NAME}"
  --split_go_aspects False
  --interpro_in_prompt "${INTERPRO_IN_PROMPT:-True}"
  --predict_interpro "${PREDICT_INTERPRO:-False}"
  --ppi_in_prompt "${PPI_IN_PROMPT:-True}"
  --include_protein_function_summary True
  --min_go_mf_freq 1
  --min_go_bp_freq 1
  --min_go_cc_freq 1
  --apply_go_filtering_to_val_test False
  --log_every_n_steps 50
  --enable_sample_generation False
  --verbose_sample_generation False
  --val_check_interval 0.2
  --debug False
)

STAGE1_DIR="${CHECKPOINT_ROOT}/stage1"
STAGE2_DIR="${CHECKPOINT_ROOT}/stage2"
mkdir -p "${STAGE1_DIR}" "${STAGE2_DIR}"

echo "== Stage 1: projector warmup =="
"${ENV_PYTHON}" "${BASE_ARGS[@]}" \
  --run_name "${RUN_NAME_STAGE1:-stage1-local}" \
  --cafa5_dataset_name "${STAGE1_DATASET_NAME}" \
  --training_stage 1 \
  --max_epochs "${STAGE1_MAX_EPOCHS:-1}" \
  --learning_rate "${STAGE1_LR:-1e-4}" \
  --warmup_ratio 0.1 \
  --text_model_finetune False \
  --checkpoint_dir "${STAGE1_DIR}"

PROJECTOR_WEIGHTS_PATH="${STAGE1_DIR}/projector_weights.pt"
GO_PROJECTOR_WEIGHTS_PATH="${STAGE1_DIR}/go_projection_weights.pt"
GO_ENCODER_WEIGHTS_PATH="${STAGE1_DIR}/go_encoder_weights.pt"

for path in "${PROJECTOR_WEIGHTS_PATH}" "${GO_PROJECTOR_WEIGHTS_PATH}" "${GO_ENCODER_WEIGHTS_PATH}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing Stage 1 artifact: ${path}" >&2
    exit 1
  fi
done

echo "== Stage 2: controller fine-tuning =="
"${ENV_PYTHON}" "${BASE_ARGS[@]}" \
  --run_name "${RUN_NAME_STAGE2:-stage2-local}" \
  --cafa5_dataset_name "${STAGE2_DATASET_NAME}" \
  --training_stage 2 \
  --max_epochs "${STAGE2_MAX_EPOCHS:-3}" \
  --learning_rate "${STAGE2_LR:-1e-4}" \
  --warmup_ratio 0.05 \
  --text_model_finetune True \
  --projector_checkpoint_path "${PROJECTOR_WEIGHTS_PATH}" \
  --go_projection_checkpoint_path "${GO_PROJECTOR_WEIGHTS_PATH}" \
  --go_encoder_checkpoint_path "${GO_ENCODER_WEIGHTS_PATH}" \
  --checkpoint_dir "${STAGE2_DIR}" \
  --every_n_train_steps "${EVERY_N_TRAIN_STEPS:-2000}"

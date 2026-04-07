#!/usr/bin/env bash
# =============================================================================
# BioReason-Pro 本地训练脚本（适配 bioreason-fast 环境 + H100）
# 用法：
#   bash scripts/run_train_local.sh [--no-go-encoder]
#
# 运行前请先确认：
#   1. GO embeddings 已生成（见下方 GO_EMBEDDINGS_PATH）
#      若尚未生成，运行：
#        bash scripts/run_generate_go_embeddings.sh
#   2. 或者加 --no-go-encoder 参数跳过 GO encoder（降低精度但可快速启动）
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_PYTHON="/home/ubuntu/miniconda3/envs/bioreason-fast/bin/python"

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "ERROR: Python not found: ${ENV_PYTHON}" >&2
  exit 1
fi

# ---------- 模式选择 ----------
USE_GO_ENCODER=1
for arg in "$@"; do
  if [[ "$arg" == "--no-go-encoder" ]]; then
    USE_GO_ENCODER=0
    echo ">> 模式: 无 GO encoder（快速启动）"
  fi
done

cd "${ROOT_DIR}"

# ---------- 环境变量 ----------
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-offline}"                         # 离线模式；如有账号改为 online
export HF_HOME="${HF_HOME:-${ROOT_DIR}/.hf_home_fast}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${ROOT_DIR}/.hf_cache_fast}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.mplconfig_fast}"
export NCCL_CUMEM_ENABLE=1
export UNSLOTH_DISABLE_FAST_GENERATION=1

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${MPLCONFIGDIR}"

# ---------- 模型 & 数据路径 ----------
TEXT_MODEL_NAME="${TEXT_MODEL_NAME:-Qwen/Qwen3-4B-Thinking-2507}"
PROTEIN_MODEL_NAME="esm3_sm_open_v1"

RUN_ROOT="${ROOT_DIR}/runs/local_train"
CHECKPOINT_ROOT="${RUN_ROOT}/checkpoints"
LOG_ROOT="${RUN_ROOT}/logs"
DATASET_CACHE_DIR="${ROOT_DIR}/.dataset_cache_fast"
CACHE_DIR="${HF_HUB_CACHE}"
STAGE1_DIR="${CHECKPOINT_ROOT}/stage1"
STAGE2_DIR="${CHECKPOINT_ROOT}/stage2"

GO_OBO_PATH="${ROOT_DIR}/bioreason2/dataset/go-basic.obo"
GO_EMBEDDINGS_PATH="${GO_EMBEDDINGS_PATH:-${ROOT_DIR}/go_embeddings}"  # 由 run_generate_go_embeddings.sh 生成

mkdir -p "${STAGE1_DIR}" "${STAGE2_DIR}" "${DATASET_CACHE_DIR}"

# ---------- 训练超参 ----------
NUM_GPUS="${NUM_GPUS:-4}"
BATCH_SIZE="${BATCH_SIZE:-1}"
GRAD_ACCUM="${GRAD_ACCUM:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
MAX_LENGTH_TEXT="${MAX_LENGTH_TEXT:-6000}"
MAX_LENGTH_PROTEIN="${MAX_LENGTH_PROTEIN:-1024}"
LORA_RANK="${LORA_RANK:-64}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
ESM_LAYER="${ESM_LAYER:-37}"
STRATEGY="${STRATEGY:-ddp_find_unused_parameters_false}"

# ---------- GO encoder 参数 ----------
if [[ "${USE_GO_ENCODER}" == "1" ]]; then
  if [[ ! -d "${GO_EMBEDDINGS_PATH}" ]] || [[ -z "$(ls -A ${GO_EMBEDDINGS_PATH} 2>/dev/null)" ]]; then
    echo "ERROR: GO embeddings 目录不存在或为空: ${GO_EMBEDDINGS_PATH}" >&2
    echo "请先运行: bash scripts/run_generate_go_embeddings.sh" >&2
    echo "或使用:   bash scripts/run_train_local.sh --no-go-encoder" >&2
    exit 1
  fi
  GO_ARGS=(
    --go_obo_path "${GO_OBO_PATH}"
    --precomputed_embeddings_path "${GO_EMBEDDINGS_PATH}"
    --go_model_finetune True
    --unified_go_encoder True
    --go_hidden_dim 512
    --go_num_gat_layers 3
    --go_num_heads 8
    --go_num_reduced_embeddings 200
    --go_embedding_dim 2560
  )
else
  GO_ARGS=(
    --go_model_finetune False
    --unified_go_encoder False
  )
fi

# ---------- 公共训练参数 ----------
BASE_ARGS=(
  train_protein_llm.py
  --cache_dir "${CACHE_DIR}"
  --wandb_project "bioreason-pro-local"
  --wandb_entity "local"
  --text_model_name "${TEXT_MODEL_NAME}"
  --protein_model_name "${PROTEIN_MODEL_NAME}"
  --strategy "${STRATEGY}"
  --use_qlora False
  --use_unsloth False
  --attn_implementation flash_attention_2
  --num_gpus "${NUM_GPUS}"
  --num_nodes 1
  --batch_size "${BATCH_SIZE}"
  --gradient_accumulation_steps "${GRAD_ACCUM}"
  --model_type protein-llm
  --dataset_type cafa5
  --cafa5_dataset "wanglab/cafa5"
  --reasoning_dataset_name "bioreason-pro-sft-reasoning-data"
  --go_gpt_predictions_column "go_pred"
  --include_ground_truth_in_final_answer False
  --add_uniprot_summary True
  --is_swissprot False
  --dataset_cache_dir "${DATASET_CACHE_DIR}"
  --structure_dir ""
  --val_split_ratio 0.1
  --max_length_protein "${MAX_LENGTH_PROTEIN}"
  --max_length_text "${MAX_LENGTH_TEXT}"
  --lora_rank "${LORA_RANK}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_dropout "${LORA_DROPOUT}"
  --protein_model_finetune False
  --protein_embedding_layer "${ESM_LAYER}"
  --interpro_dataset_name "interpro_metadata"
  --interpro_in_prompt True
  --predict_interpro False
  --ppi_in_prompt True
  --include_protein_function_summary True
  --split_go_aspects False
  --include_go_defs False
  --min_go_mf_freq 1
  --min_go_bp_freq 1
  --min_go_cc_freq 1
  --apply_go_filtering_to_val_test False
  --return_answer_in_batch False
  --num_workers "${NUM_WORKERS}"
  --weight_decay 0.01
  --seed 23
  --save_top_k 1
  --log_every_n_steps 50
  --enable_sample_generation False
  --val_check_interval 0.2
  --debug False
  "${GO_ARGS[@]}"
)

# ==========================================================================
# Stage 1: Projector + GO encoder 预热（冻结 LLM）
# ==========================================================================
echo ""
echo "=========================================="
echo "Stage 1: Projector 预热"
echo "=========================================="

"${ENV_PYTHON}" "${BASE_ARGS[@]}" \
  --run_name "stage1-local-qwen3-4b" \
  --cafa5_dataset_name "bioreason-pro-sft-reasoning-data" \
  --training_stage 1 \
  --max_epochs "${STAGE1_MAX_EPOCHS:-1}" \
  --learning_rate "${STAGE1_LR:-1e-4}" \
  --warmup_ratio 0.1 \
  --text_model_finetune False \
  --checkpoint_dir "${STAGE1_DIR}" \
  --every_n_train_steps "${EVERY_N_TRAIN_STEPS:-5000}"

PROJECTOR_WEIGHTS="${STAGE1_DIR}/projector_weights.pt"
if [[ ! -f "${PROJECTOR_WEIGHTS}" ]]; then
  echo "ERROR: Stage 1 失败，未找到 projector_weights.pt" >&2
  exit 1
fi
echo "Stage 1 完成: ${PROJECTOR_WEIGHTS}"

# ==========================================================================
# Stage 2: 全模型微调（解冻 LLM + LoRA）
# ==========================================================================
echo ""
echo "=========================================="
echo "Stage 2: 全模型微调"
echo "=========================================="

CKPT_ARG=""
if [[ -f "${STAGE2_DIR}/last.ckpt" ]]; then
  echo "发现已有 checkpoint，断点续训: ${STAGE2_DIR}/last.ckpt"
  CKPT_ARG="--ckpt_path ${STAGE2_DIR}/last.ckpt"
fi

GO_CKPT_ARGS=()
if [[ "${USE_GO_ENCODER}" == "1" ]]; then
  GO_PROJECTOR="${STAGE1_DIR}/go_projection_weights.pt"
  GO_ENCODER_CKPT="${STAGE1_DIR}/go_encoder_weights.pt"
  if [[ -f "${GO_PROJECTOR}" ]] && [[ -f "${GO_ENCODER_CKPT}" ]]; then
    GO_CKPT_ARGS=(
      --go_projection_checkpoint_path "${GO_PROJECTOR}"
      --go_encoder_checkpoint_path "${GO_ENCODER_CKPT}"
    )
  fi
fi

"${ENV_PYTHON}" "${BASE_ARGS[@]}" \
  --run_name "stage2-local-qwen3-4b" \
  --cafa5_dataset_name "bioreason-pro-sft-reasoning-data" \
  --training_stage 2 \
  --max_epochs "${STAGE2_MAX_EPOCHS:-3}" \
  --learning_rate "${STAGE2_LR:-5e-5}" \
  --warmup_ratio 0.05 \
  --text_model_finetune True \
  --projector_checkpoint_path "${PROJECTOR_WEIGHTS}" \
  --checkpoint_dir "${STAGE2_DIR}" \
  --every_n_train_steps "${EVERY_N_TRAIN_STEPS:-2000}" \
  "${GO_CKPT_ARGS[@]}" \
  ${CKPT_ARG}

echo ""
echo "训练完成！Checkpoints 保存在: ${CHECKPOINT_ROOT}"

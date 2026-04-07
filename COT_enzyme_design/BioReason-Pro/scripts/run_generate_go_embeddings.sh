#!/usr/bin/env bash
# =============================================================================
# 生成 GO term 预计算嵌入向量
# 使用本地 BioReason-Pro SFT 模型（Qwen3-4B）对每个 GO term 进行编码
# 输出: go_embeddings/GO_XXXXXXX.safetensors（共约 43,000 个文件）
# 预计耗时: ~10-20 分钟（H100 单卡）
# =============================================================================
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_PYTHON="/home/ubuntu/miniconda3/envs/bioreason-fast/bin/python"

MODEL_PATH="${MODEL_PATH:-${ROOT_DIR}/.hf_snapshots/bioreason-pro-sft}"
OBO_PATH="${ROOT_DIR}/bioreason2/dataset/go-basic.obo"
OUTPUT_DIR="${ROOT_DIR}/go_embeddings"
BATCH_SIZE="${BATCH_SIZE:-128}"
DEVICE="${DEVICE:-cuda}"

export HF_HOME="${ROOT_DIR}/.hf_home_fast"
export HF_HUB_CACHE="${ROOT_DIR}/.hf_cache_fast"
export MPLCONFIGDIR="${ROOT_DIR}/.mplconfig_fast"

echo "== 生成 GO term 嵌入向量 =="
echo "模型路径 : ${MODEL_PATH}"
echo "OBO 文件 : ${OBO_PATH}"
echo "输出目录 : ${OUTPUT_DIR}"
echo "Batch    : ${BATCH_SIZE}"
echo "Device   : ${DEVICE}"
echo ""

"${ENV_PYTHON}" "${ROOT_DIR}/scripts/generate_go_embeddings.py" \
  --obo_path "${OBO_PATH}" \
  --model_path "${MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --batch_size "${BATCH_SIZE}" \
  --device "${DEVICE}" \
  --resume

echo ""
echo "完成！GO embeddings 保存在: ${OUTPUT_DIR}"
echo "下一步运行训练: bash scripts/run_train_local.sh"

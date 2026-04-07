#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
ENV_PYTHON="${ENV_PYTHON:-/home/ubuntu/miniconda3/envs/pxdesign311cu121/bin/python}"
INSTALL_UNSLOTH="${INSTALL_UNSLOTH:-0}"
TORCH_WHL_TAG="${TORCH_WHL_TAG:-torch-2.3.0+cu121}"
PYG_WHL_URL="${PYG_WHL_URL:-https://data.pyg.org/whl/${TORCH_WHL_TAG}.html}"
MPLCONFIGDIR="${MPLCONFIGDIR:-${ROOT_DIR}/.mplconfig}"

if [[ ! -x "${ENV_PYTHON}" ]]; then
  echo "Python interpreter not found: ${ENV_PYTHON}" >&2
  exit 1
fi

echo "Using python: ${ENV_PYTHON}"
"${ENV_PYTHON}" --version
mkdir -p "${MPLCONFIGDIR}"

PIP=("${ENV_PYTHON}" -m pip)

"${ENV_PYTHON}" -m pip install --upgrade pip setuptools wheel

# The repo expects the modern EvolutionaryScale `esm` package with esm3 modules.
"${ENV_PYTHON}" -m pip uninstall -y fair-esm esm >/dev/null 2>&1 || true
"${ENV_PYTHON}" -m pip install "esm>=3.2.1" --no-deps
"${ENV_PYTHON}" -m pip install \
  brotli \
  cloudpathlib \
  msgpack-numpy \
  tenacity \
  zstd \
  torchvision==0.18.1 \
  torchtext==0.18.0

# Core Python dependencies needed by the training path.
"${ENV_PYTHON}" -m pip install -r "${ROOT_DIR}/scripts/requirements-train-minimal-cu121.txt"

# PyG wheels must match the installed torch/CUDA stack.
"${ENV_PYTHON}" -m pip install \
  pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
  -f "${PYG_WHL_URL}"

# Optional but useful for the default staged script. Keep it opt-in because
# version compatibility with local torch/cuda stacks can vary.
if [[ "${INSTALL_UNSLOTH}" == "1" ]]; then
  "${ENV_PYTHON}" -m pip install "unsloth"
fi

# Install the local package without pulling the heavy pyproject dependency set.
"${ENV_PYTHON}" -m pip install -e "${ROOT_DIR}" --no-deps

echo
echo "Running environment check..."
MPLCONFIGDIR="${MPLCONFIGDIR}" PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}" "${ENV_PYTHON}" "${ROOT_DIR}/scripts/check_bioreason_train_env.py"

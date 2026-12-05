#!/usr/bin/env bash
#
# Installation script for Safe In-Context Reinforcement Learning.
#
# Creates a uv-managed virtual environment and installs every dependency with
# versions pinned to a known-good, mutually compatible set. Run from the repo
# root:
#
#     ./install.sh
#
# then activate the environment with `source .venv/bin/activate`.
#
set -euo pipefail

# --- Configuration ------------------------------------------------------------
PYTHON_VERSION="3.10"

# PyTorch build. The cu124 wheels work with CUDA >= 12.4 drivers. If your
# system CUDA is different, change the index URL accordingly (e.g. cu121,
# cu126) -- flash-attn must build against the torch you install here.
TORCH_VERSION="2.6.0"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu124"

# FlashAttention 2. This version builds cleanly from source against torch 2.6.
FLASH_ATTN_VERSION="2.7.4.post1"

# safety-gymnasium: stock upstream at a pinned commit. We do not modify it --
# envs/mujoco/patch.py monkeypatches it at runtime.
SAFETY_GYM_REPO="https://github.com/PKU-Alignment/safety-gymnasium.git"
SAFETY_GYM_COMMIT="bfa1c945aafcd65a6b568f95d63ed9b2670046ba"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# --- Virtual environment ------------------------------------------------------
uv venv --python "$PYTHON_VERSION"
# shellcheck disable=SC1091
source .venv/bin/activate

# --- PyTorch (CUDA-matched) ---------------------------------------------------
uv pip install "torch==${TORCH_VERSION}" --index-url "$TORCH_INDEX_URL"

# --- Build dependencies for flash-attn / amago --------------------------------
# These are installed with --no-build-isolation, so their build-time imports
# (torch, psutil, ninja, packaging, setuptools, wheel) must be present first.
uv pip install psutil ninja packaging setuptools wheel

# --- AMAGO --------------------------------------------------------------------
# Installed without the [flash] extra so we can pin flash-attn ourselves below.
uv pip install -e ./amago --no-build-isolation

# --- FlashAttention 2 (pinned) ------------------------------------------------
# Builds from source against the installed torch; this can take several minutes.
uv pip install "flash-attn==${FLASH_ATTN_VERSION}" --no-build-isolation

# --- safety-gymnasium ---------------------------------------------------------
if [ ! -d safety-gymnasium ]; then
    git clone "$SAFETY_GYM_REPO" safety-gymnasium
fi
git -C safety-gymnasium checkout "$SAFETY_GYM_COMMIT"
uv pip install -e ./safety-gymnasium

# --- Project requirements -----------------------------------------------------
# Installed LAST so that numpy==2.2.6 / mujoco==3.1.6 take precedence over the
# older versions safety-gymnasium pulls in. The resulting MuJoCo/NumPy version
# mismatch is intentional and does not affect training or inference.
UV_HTTP_TIMEOUT=300 uv pip install -r requirements.txt

echo
echo "Installation complete. Activate the environment with:"
echo "    source .venv/bin/activate"

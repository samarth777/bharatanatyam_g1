#!/usr/bin/env bash
# Cluster environment for Bharatanatyam G1 NablaMimic pipeline (IBM Spectrum LSF, H100 80GB HBM3)
# Source this file in BOTH login-node and compute-node scripts.

export WORK_DIR="/u/samarth0710/bharatanatyam_g1"

# Zero $HOME cache pollution — all caches live inside $WORK_DIR
export XDG_CACHE_HOME="$WORK_DIR/.cache"
export NABLAPO_DATA="$WORK_DIR/.cache/nablapo"
export MENAGERIE_DIR="$WORK_DIR/assets/mujoco_menagerie"
export HF_HOME="$WORK_DIR/.cache/huggingface"
export TORCH_HOME="$WORK_DIR/.cache/torch"
export WARP_CACHE_PATH="$WORK_DIR/.cache/warp"
export JAX_COMPILATION_CACHE_DIR="$WORK_DIR/.cache/jax"
export PIP_CACHE_DIR="$WORK_DIR/.cache/pip"
export UV_CACHE_DIR="$WORK_DIR/.cache/uv"
export MPLCONFIGDIR="$WORK_DIR/.cache/matplotlib"
export TMPDIR="$WORK_DIR/tmp"

# Pinned CUDA 12.9.86 toolkit (matches NablaMimic requirements-lock.txt)
export CUDA_HOME="/opt/share/cuda-12.9"
export CUDA_PATH="$CUDA_HOME"
export NVCC="$CUDA_HOME/bin/nvcc"
export PATH="$WORK_DIR/tools/bin:$CUDA_HOME/bin:$HOME/.local/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Python 3.12 (for NablaMimic / GMR) and 3.10 (for GVHMR)
export PYTHON312="/usr/bin/python3.12"
export PYTHON310="/u/samarth0710/.local/share/uv/python/cpython-3.10-linux-x86_64-gnu/bin/python3.10"

# Runtime flags for JAX / MuJoCo / NablaMimic
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# Pinned LSF GPU target (1x NVIDIA H100 80GB HBM3, sm_90)
export LSF_QUEUE="normal"
export LSF_GPU_MODEL="NVIDIAH10080GBHBM3"
export LSF_GPU_REQ="num=1:mode=exclusive_process:j_exclusive=yes:gmodel=${LSF_GPU_MODEL}"

mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$NABLAPO_DATA" "$HF_HOME" "$TORCH_HOME" \
         "$WARP_CACHE_PATH" "$JAX_COMPILATION_CACHE_DIR" "$PIP_CACHE_DIR" \
         "$UV_CACHE_DIR" "$MPLCONFIGDIR" "$WORK_DIR/tools/bin"

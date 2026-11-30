#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 3 ]; then
  echo "usage: $0 CONFIG OUTPUT_DIR MASTER_PORT" >&2
  exit 2
fi

CONFIG="$1"
OUTPUT="$2"
MASTER_PORT="$3"
PROJECT="${LINGBOT_PROJECT:-/path/to/lingbot-vla}"
AUTODL_TMP="${AUTODL_TMP:-/path/to/autodl-tmp}"
CONDA_SH="${CONDA_SH:-/path/to/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-lingbotvla}"
QWEN25_PATH="${QWEN25_PATH:-$AUTODL_TMP/data/models/Qwen2.5-VL-3B-Instruct}"
LOG="${OUTPUT}/train_launcher.log"

mkdir -p "$OUTPUT"
cd "$PROJECT"
source "$CONDA_SH"
conda activate "$CONDA_ENV"

export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN25_PATH
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MIN_SWAP_FREE_GB=0
export MIN_RUNTIME_SWAP_FREE_GB=0
export MIN_MEM_AVAILABLE_GB=8
export MIN_RUNTIME_MEM_AVAILABLE_GB=4
export MIN_FREE_DISK_GB=4
export DISK_CHECK_PATH="$AUTODL_TMP"

{
  echo "==== V0 LoRA training started: $(date '+%F %T') ===="
  echo "config=$CONFIG"
  echo "output=$OUTPUT"
  echo "master_port=$MASTER_PORT"
  df -h / "$AUTODL_TMP" || true
  nvidia-smi || true
  bash train.sh tasks/vla/train_lingbotvla.py "$CONFIG"
  echo "==== V0 LoRA training finished: $(date '+%F %T') ===="
} 2>&1 | tee -a "$LOG"

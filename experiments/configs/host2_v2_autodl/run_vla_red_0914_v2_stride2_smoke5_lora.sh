#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/lingbot-vla
CONFIG=configs/vla/my_vla_red_200_0914_v2_stride2_lora_smoke5.yaml
OUTPUT=/path/to/autodl-tmp/output/realman_7d_red_0914_v2_attention_stride2_smoke5_lora
LOG=${OUTPUT}/train_screen.log

cd "$PROJECT"
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT=${MASTER_PORT:-29652}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MIN_SWAP_FREE_GB=0
export MIN_RUNTIME_SWAP_FREE_GB=0
export MIN_MEM_AVAILABLE_GB=8
export MIN_RUNTIME_MEM_AVAILABLE_GB=4
export MIN_FREE_DISK_GB=${MIN_FREE_DISK_GB:-8}
export DISK_CHECK_PATH=/path/to/autodl-tmp

mkdir -p "$OUTPUT"
{
  echo "==== V2 stride2 smoke5 LoRA VLA training started: $(date '+%F %T') ===="
  echo "project=$PROJECT"
  echo "config=$CONFIG"
  echo "dataset=/path/to/autodl-tmp/data/机械臂轨迹数据/realman_7d_red_0914_v2_attention_stride2_smoke5"
  echo "output=$OUTPUT"
  df -h / /path/to/autodl-tmp || true
  nvidia-smi || true
  bash train.sh tasks/vla/train_lingbotvla.py "$CONFIG"
  echo "==== V2 stride2 smoke5 LoRA VLA training finished: $(date '+%F %T') ===="
} 2>&1 | tee -a "$LOG"

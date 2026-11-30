#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export MIN_FREE_DISK_GB=5
export DISK_CHECK_PATH=/path/to/autodl-tmp
export MIN_MEM_AVAILABLE_GB=1
export MIN_SWAP_FREE_GB=0
mkdir -p /path/to/autodl-tmp/output/realman_7d_blocks_color_merged
exec bash train.sh tasks/vla/train_lingbotvla.py configs/vla/my_vla_color_blocks.yaml 2>&1 | tee -a /path/to/autodl-tmp/output/realman_7d_blocks_color_merged/train_screen.log

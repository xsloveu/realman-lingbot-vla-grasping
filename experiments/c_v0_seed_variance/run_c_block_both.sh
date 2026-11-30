#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/lingbot-vla
DATA=/path/to/autodl-tmp/data/机械臂轨迹数据/V0_VLA_dataset/realman_7d_red_0914_v0_stride2_full200
NORM="$PROJECT/assets/norm_stats/realman_7d_red_200_0914_merged.json"
SCRIPT=/path/to/autodl-tmp/c_seed_eval.py

cd "$PROJECT"
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export PYTHONPATH="$PROJECT:/path/to/lerobot/src"
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

python "$SCRIPT" \
  --model_path /path/to/autodl-tmp/hf_ckpts/v0_seed7_lora_200_15_global_step_60000 \
  --norm_path "$NORM" \
  --data_path "$DATA" \
  --save_dir /path/to/autodl-tmp/c_block_seed7 \
  --seed_name seed7 \
  --starts 50 \
  --skip_image_swap \
  >/path/to/autodl-tmp/c_block_seed7.log 2>&1

python "$SCRIPT" \
  --model_path /path/to/autodl-tmp/hf_ckpts/v0_seed123_lora_200_15_global_step_60000 \
  --norm_path "$NORM" \
  --data_path "$DATA" \
  --save_dir /path/to/autodl-tmp/c_block_seed123 \
  --seed_name seed123 \
  --starts 50 \
  --skip_image_swap \
  >/path/to/autodl-tmp/c_block_seed123.log 2>&1

echo "C block shift evaluation complete" > /path/to/autodl-tmp/c_block_complete.txt

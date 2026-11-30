#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=0
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/path/to/autodl-tmp/hf_cache
export TRANSFORMERS_CACHE=/path/to/autodl-tmp/hf_cache
MODEL_PATH=/path/to/autodl-tmp/output/realman_7d_gripper/checkpoints/global_step_33150/hf_ckpt
NORM_PATH=/path/to/lingbot-vla/assets/norm_stats/realman_7d_gripper.json
if [ ! -d "$MODEL_PATH" ] || ! ls "$MODEL_PATH"/*.safetensors >/dev/null 2>&1; then
  echo "Missing hf_ckpt at $MODEL_PATH"
  echo "Run: bash /path/to/autodl-tmp/prepare_vla_7d_hf_ckpt_33150.sh"
  exit 2
fi
python -m deploy.lingbot_vla_policy \
  --model_path "$MODEL_PATH" \
  --port 8006 \
  --use_length 30 \
  --norm_path "$NORM_PATH"

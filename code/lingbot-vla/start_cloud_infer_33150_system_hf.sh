#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=0
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/path/to/autodl-tmp/hf_cache
export TRANSFORMERS_CACHE=/path/to/autodl-tmp/hf_cache
MODEL_PATH=/path/to/lingbot-vla/hf_ckpts/realman_7d_gripper_global_step_33150
NORM_PATH=/path/to/lingbot-vla/assets/norm_stats/realman_7d_gripper.json
exec /path/to/miniconda3/envs/lingbotvla/bin/python -m deploy.lingbot_vla_policy \
  --model_path "$MODEL_PATH" \
  --port 8006 \
  --use_length 30 \
  --norm_path "$NORM_PATH"

#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla

PY=/path/to/miniconda3/envs/lingbotvla/bin/python
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export PATH=/path/to/miniconda3/envs/lingbotvla/bin:$PATH
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

exec "$PY" -m deploy.lingbot_vla_policy \
  --model_path /path/to/autodl-tmp/hf_ckpts/realman_7d_red_200_0914_lora_global_step_120000 \
  --port 6006 \
  --use_length 50 \
  --norm_path /path/to/lingbot-vla/assets/norm_stats/realman_7d_red_200_0914_merged.json

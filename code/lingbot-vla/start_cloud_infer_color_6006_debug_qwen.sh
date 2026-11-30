#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
PY=/path/to/miniconda3/envs/lingbotvla/bin/python
exec "$PY" -m deploy.lingbot_vla_policy \
  --model_path /path/to/lingbot-vla/hf_ckpts/realman_7d_blocks_color_merged_global_step_23400 \
  --port 6006 \
  --use_length 30 \
  --norm_path /path/to/lingbot-vla/assets/norm_stats/realman_7d_blocks_color_merged.json \
  --debug_vision_dir /path/to/lingbot-vla/debug_qwen_vision_6006 \
  --debug_save_every 1 \
  --debug_qwen_vision \
  --debug_qwen_prompt "Describe this robot camera image for debugging. State which colored blocks are visible, whether the gripper is visible, where the requested target appears, and whether the scene looks suitable for grasping."

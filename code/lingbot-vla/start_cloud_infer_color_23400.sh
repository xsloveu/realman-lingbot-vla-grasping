#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export CUDA_VISIBLE_DEVICES=0
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
PY=/path/to/miniconda3/envs/lingbotvla/bin/python
"$PY" - <<'PYTEST'
import sys
print('python:', sys.executable)
import draccus, lerobot, lingbotvla
print('preflight imports ok')
PYTEST
exec "$PY" -m deploy.lingbot_vla_policy \
  --model_path /path/to/lingbot-vla/hf_ckpts/realman_7d_blocks_color_merged_global_step_23400 \
  --port 8006 \
  --use_length 30 \
  --norm_path /path/to/lingbot-vla/assets/norm_stats/realman_7d_blocks_color_merged.json

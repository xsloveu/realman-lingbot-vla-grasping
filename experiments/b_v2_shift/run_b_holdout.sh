#!/usr/bin/env bash
set -euo pipefail

cd /path/to/lingbot-vla
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:/path/to/autodl-tmp/b_eval
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MODEL=/path/to/autodl-tmp/hf_ckpts/realman_7d_red_0908_v2_lora_global_step_60000
NORM=/path/to/lingbot-vla/assets/norm_stats/realman_7d_red_0908_merged.json
DATA=/path/to/autodl-tmp/b_data/V2_new95_train_format

python /path/to/autodl-tmp/b_eval/b_offline_eval.py \
  --model_path "$MODEL" \
  --norm_path "$NORM" \
  --data_path "$DATA" \
  --save_dir /path/to/autodl-tmp/b_results/v2_095_holdout \
  --label v2_095_holdout \
  --episode_start 0 \
  --episode_end 94 \
  --resume \
  --starts 0 100 200 \
  > /path/to/autodl-tmp/b_results/v2_095_holdout.log 2>&1

python /path/to/autodl-tmp/b_eval/analyze_b_offline.py \
  --eval_dir /path/to/autodl-tmp/b_results/v2_095_holdout \
  > /path/to/autodl-tmp/b_results/v2_095_holdout_analyze.log 2>&1

echo complete > /path/to/autodl-tmp/b_results/B_COMPLETE

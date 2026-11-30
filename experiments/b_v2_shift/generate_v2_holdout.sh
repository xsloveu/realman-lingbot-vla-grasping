#!/usr/bin/env bash
set -euo pipefail

cd /path/to/lingbot-vla
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

PACKAGE=/path/to/autodl-tmp/b_eval/v2_yolo_attention_client_package
SOURCE=/path/to/autodl-tmp/data/机械臂轨迹数据/red_0914_new95_stage/realman_7d_gripper_0908_30fps_05
OUTPUT=/path/to/autodl-tmp/b_data/V2_new95_train_format

python "$PACKAGE/build_v2_vla_dataset.py" \
  --source "$SOURCE" \
  --output "$OUTPUT" \
  --config "$PACKAGE/config_v2_train_dataset.yaml" \
  --codec mpeg4 \
  > /path/to/autodl-tmp/b_results/generate_v2_holdout.log 2>&1

echo complete > /path/to/autodl-tmp/b_results/PROMPT_COMPLETE

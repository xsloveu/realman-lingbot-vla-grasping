#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/lingbot-vla
CONFIG=/path/to/lingbot-vla/configs/vla/my_vla_red_200_0914_lora_4090.yaml
DATA=/path/to/autodl-tmp/data/机械臂轨迹数据/realman_7d_red_200_0914_merged
OUTPUT=/path/to/autodl-tmp/output/realman_7d_red_200_0914_lora
NORM=/path/to/lingbot-vla/assets/norm_stats/realman_7d_red_200_0914_merged.json
LOG=${OUTPUT}/train_screen.log

mkdir -p "$OUTPUT" /path/to/lingbot-vla/assets/norm_stats
cd "$PROJECT"

source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla

export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MIN_SWAP_FREE_GB=0
export MIN_RUNTIME_SWAP_FREE_GB=0
export MIN_MEM_AVAILABLE_GB=8
export MIN_RUNTIME_MEM_AVAILABLE_GB=4
export MIN_FREE_DISK_GB=10
export DISK_CHECK_PATH=/path/to/autodl-tmp
export MASTER_PORT=${MASTER_PORT:-29630}

{
  echo "==== red_200_0914 LoRA VLA training start: $(date '+%F %T') ===="
  echo "project: $PROJECT"
  echo "config:  $CONFIG"
  echo "data:    $DATA"
  echo "output:  $OUTPUT"
  echo "norm:    $NORM"
  echo "---- dataset meta ----"
  /path/to/miniconda3/bin/python - <<'PY'
import json, pathlib
root=pathlib.Path('/path/to/autodl-tmp/data/机械臂轨迹数据/realman_7d_red_200_0914_merged')
info=json.loads((root/'meta/info.json').read_text())
print('total_episodes =', info.get('total_episodes'))
print('total_frames   =', info.get('total_frames'))
print('fps            =', info.get('fps'))
print('task           =', (root/'meta/tasks.jsonl').read_text().splitlines()[0])
PY
  echo "---- disk before ----"
  df -h / /path/to/autodl-tmp
  echo "---- gpu before ----"
  nvidia-smi || true

  if [ ! -s "$NORM" ]; then
    echo "Computing norm stats with project train.sh ..."
    bash train.sh scripts/compute_norm.py "$CONFIG"
  else
    echo "Norm stats already exists: $NORM"
  fi

  echo "Starting LoRA training ..."
  bash train.sh tasks/vla/train_lingbotvla.py "$CONFIG"
  echo "==== red_200_0914 LoRA VLA training finished: $(date '+%F %T') ===="
} 2>&1 | tee -a "$LOG"

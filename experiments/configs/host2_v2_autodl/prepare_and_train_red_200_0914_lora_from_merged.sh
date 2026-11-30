#!/usr/bin/env bash
set -euo pipefail
PROJECT=/path/to/lingbot-vla
DATA_ROOT=/path/to/autodl-tmp/data/机械臂轨迹数据
OLD=${DATA_ROOT}/realman_7d_red_0908_merged
NEW_ARCHIVE=${DATA_ROOT}/realman_7d_red_0914_new95.tar.gz
EXPECTED_SIZE=400800624
STAGE=${DATA_ROOT}/red_0914_new95_stage
NEW_DIR=${STAGE}/realman_7d_gripper_0908_30fps_05
MERGED=${DATA_ROOT}/realman_7d_red_200_0914_merged
CONFIG=${PROJECT}/configs/vla/my_vla_red_200_0914_lora_4090.yaml
NORM=${PROJECT}/assets/norm_stats/realman_7d_red_200_0914_merged.json
OUTPUT=/path/to/autodl-tmp/output/realman_7d_red_200_0914_lora
LOG=${OUTPUT}/train_screen.log
mkdir -p "$OUTPUT" "$DATA_ROOT"
echo "==== red_200_0914 LoRA prepare/train started: $(date '+%F %T') ====" | tee -a "$LOG"
echo "old dataset: $OLD" | tee -a "$LOG"
echo "new archive: $NEW_ARCHIVE expected=$EXPECTED_SIZE" | tee -a "$LOG"
while true; do
  if [ -f "$NEW_ARCHIVE" ]; then
    size=$(stat -c %s "$NEW_ARCHIVE" || echo 0)
    echo "new archive size=${size}/${EXPECTED_SIZE}" | tee -a "$LOG"
    if [ "$size" -eq "$EXPECTED_SIZE" ]; then
      break
    fi
  else
    echo "new archive not found yet" | tee -a "$LOG"
  fi
  sleep 60
done
cd "$PROJECT"
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export CUDA_VISIBLE_DEVICES=0
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export QWEN25_PATH=/path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export MALLOC_ARENA_MAX=2
export MIN_SWAP_FREE_GB=0
export MIN_RUNTIME_SWAP_FREE_GB=0
export MIN_MEM_AVAILABLE_GB=8
export MIN_RUNTIME_MEM_AVAILABLE_GB=4
export MIN_FREE_DISK_GB=${MIN_FREE_DISK_GB:-10}
export DISK_CHECK_PATH=/path/to/autodl-tmp
export MASTER_PORT=${MASTER_PORT:-29630}
echo "Disk before extract:" | tee -a "$LOG"
df -h / /path/to/autodl-tmp | tee -a "$LOG"
rm -rf "$STAGE" "$MERGED"
mkdir -p "$STAGE"
tar -xzf "$NEW_ARCHIVE" -C "$STAGE"
if [ ! -d "$OLD" ]; then
  echo "Missing old dataset: $OLD" | tee -a "$LOG"
  exit 1
fi
if [ ! -d "$NEW_DIR" ]; then
  echo "Missing extracted new dataset: $NEW_DIR" | tee -a "$LOG"
  find "$STAGE" -maxdepth 3 -type d | tee -a "$LOG"
  exit 1
fi
echo "Merging old 105 + new 95 into $MERGED" | tee -a "$LOG"
python scripts/merge_lerobot_v21.py --sources "$OLD,$NEW_DIR" --output "$MERGED" --fps 30 2>&1 | tee -a "$LOG"
/path/to/miniconda3/envs/lingbotvla/bin/python - <<PY 2>&1 | tee -a "$LOG"
from pathlib import Path
import json
p=Path(r"$MERGED")
info=json.load(open(p/'meta'/'info.json', encoding='utf-8'))
task=json.loads(open(p/'meta'/'tasks.jsonl', encoding='utf-8').readline())['task']
print('merged_dataset=', p)
print('total_episodes=', info.get('total_episodes'))
print('total_frames=', info.get('total_frames'))
print('fps=', info.get('fps'))
print('task=', task)
print('size_gb=', round(sum(x.stat().st_size for x in p.rglob('*') if x.is_file())/1024**3, 2))
PY
cat > "$CONFIG" <<YAML
model:
  model_path: /path/to/autodl-tmp/data/models/lingbot-vla-4b
  tokenizer_path: /path/to/autodl-tmp/data/models/Qwen2.5-VL-3B-Instruct

data:
  datasets_type: vla
  data_name: my_robot
  train_path: $MERGED
  joints:
    - arm.position: 6
    - effector.position: 1
  cameras:
    - camera_front
  num_workers: 0
  prefetch_factor: 1
  pin_memory: false
  norm_type: meanstd
  norm_stats_file: assets/norm_stats/realman_7d_red_200_0914_merged.json

train:
  output_dir: $OUTPUT
  data_parallel_mode: fsdp2
  enable_full_shard: false
  module_fsdp_enable: true
  use_compile: false
  rmpad: false
  rmpad_with_pos_ids: false
  ulysses_parallel_size: 1
  freeze_vision_encoder: true
  tokenizer_max_length: 72
  max_action_dim: 75
  max_state_dim: 75
  lr: 5.0e-5
  lr_decay_style: constant
  micro_batch_size: 1
  gradient_accumulation_steps: 1
  max_steps: 60000
  ckpt_manager: dcp
  save_steps: 1000
  checkpoint_keep_limit: 2
  save_epochs: 0
  save_hf_weights: false
  enable_mixed_precision: true
  enable_fp32: false
  enable_resume: true
  empty_cache_steps: 1
  enable_forward_prefetch: false
  enable_gradient_checkpointing: true
  enable_activation_offload: false
  activation_gpu_limit: 0.0
  use_cache: false
  train_expert_only: true
  enable_lora: true
  lora_scope: qwen_expert
  lora_rank: 8
  lora_alpha: 16
  lora_target_modules: q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj
  lora_train_action_heads: true
YAML
echo "Computing norm stats: $NORM" | tee -a "$LOG"
rm -f "$NORM"
python scripts/compute_norm.py "$CONFIG" 2>&1 | tee -a "$LOG"
echo "Starting LoRA training" | tee -a "$LOG"
df -h / /path/to/autodl-tmp | tee -a "$LOG"
nvidia-smi | tee -a "$LOG"
bash train.sh tasks/vla/train_lingbotvla.py "$CONFIG" 2>&1 | tee -a "$LOG"
echo "==== red_200_0914 LoRA training finished: $(date '+%F %T') ====" | tee -a "$LOG"
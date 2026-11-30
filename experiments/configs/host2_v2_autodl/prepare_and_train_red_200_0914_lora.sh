#!/usr/bin/env bash
set -euo pipefail

PROJECT=/path/to/lingbot-vla
DATA_ROOT=/path/to/autodl-tmp/data/机械臂轨迹数据
ARCHIVE=${DATA_ROOT}/realman_7d_red_200_0914_raw.tar.gz
EXPECTED_SIZE=842153666
STAGE=${DATA_ROOT}/red_200_0914_raw_stage
MERGED=${DATA_ROOT}/realman_7d_red_200_0914_merged
CONFIG=${PROJECT}/configs/vla/my_vla_red_200_0914_lora_4090.yaml
NORM=${PROJECT}/assets/norm_stats/realman_7d_red_200_0914_merged.json
OUTPUT=/path/to/autodl-tmp/output/realman_7d_red_200_0914_lora
LOG=${OUTPUT}/train_screen.log

mkdir -p "$OUTPUT" "$DATA_ROOT"
echo "==== red_200_0914 prepare/train started: $(date '+%F %T') ====" | tee -a "$LOG"
echo "Waiting for archive: $ARCHIVE" | tee -a "$LOG"
while true; do
  if [ -f "$ARCHIVE" ]; then
    size=$(stat -c %s "$ARCHIVE" || echo 0)
    echo "archive size=${size}/${EXPECTED_SIZE}" | tee -a "$LOG"
    if [ "$size" -eq "$EXPECTED_SIZE" ]; then
      break
    fi
  else
    echo "archive not found yet" | tee -a "$LOG"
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
tar -xzf "$ARCHIVE" -C "$STAGE"

ROOT_DIR=$(find "$STAGE" -mindepth 1 -maxdepth 1 -type d | head -n 1)
if [ -z "${ROOT_DIR:-}" ]; then
  echo "No extracted root directory found" | tee -a "$LOG"
  exit 1
fi

mapfile -t SOURCES < <(find "$ROOT_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
if [ "${#SOURCES[@]}" -lt 1 ]; then
  echo "No source datasets found under $ROOT_DIR" | tee -a "$LOG"
  exit 1
fi
SOURCES_CSV=$(IFS=,; echo "${SOURCES[*]}")

echo "Merging ${#SOURCES[@]} datasets into $MERGED" | tee -a "$LOG"
printf '  %s\n' "${SOURCES[@]}" | tee -a "$LOG"
python scripts/merge_lerobot_v21.py --sources "$SOURCES_CSV" --output "$MERGED" --fps 30 2>&1 | tee -a "$LOG"

python - <<PY 2>&1 | tee -a "$LOG"
import json, pathlib
p=pathlib.Path(r"$MERGED")
info=json.load(open(p/'meta'/'info.json', encoding='utf-8'))
task=json.loads(open(p/'meta'/'tasks.jsonl', encoding='utf-8').readline())['task']
print('merged_dataset=', p)
print('total_episodes=', info.get('total_episodes'))
print('total_frames=', info.get('total_frames'))
print('fps=', info.get('fps'))
print('task=', task)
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

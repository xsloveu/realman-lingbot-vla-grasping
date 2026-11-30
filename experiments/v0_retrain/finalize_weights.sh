#!/usr/bin/env bash
set -euo pipefail

PROJECT="${LINGBOT_PROJECT:-/path/to/lingbot-vla}"
AUTODL_TMP="${AUTODL_TMP:-/path/to/autodl-tmp}"
CONDA_SH="${CONDA_SH:-/path/to/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-lingbotvla}"
QWEN25_PATH="${QWEN25_PATH:-$AUTODL_TMP/data/models/Qwen2.5-VL-3B-Instruct}"
LOG="$AUTODL_TMP/output/v0_vla_seed123_lora_200_15/train_launcher.log"
SEED123_CKPT="$AUTODL_TMP/output/v0_vla_seed123_lora_200_15/checkpoints/global_step_60000/lora_train_state.pt"
SEED7_ROOT="$AUTODL_TMP/v0_seed7_artifacts"
SEED7_CKPT="$SEED7_ROOT/checkpoints/global_step_60000/lora_train_state.pt"
OUT123="$AUTODL_TMP/hf_ckpts/v0_seed123_lora_200_15_global_step_60000"
OUT7="$AUTODL_TMP/hf_ckpts/v0_seed7_lora_200_15_global_step_60000"
REPORT="$AUTODL_TMP/v0_finalize_report.log"

{
  echo "==== finalize started: $(date '+%F %T') ===="

  while ! grep -q "V0 LoRA training finished" "$LOG" 2>/dev/null; do
    sleep 60
  done
  while [ ! -s "$SEED7_CKPT" ]; do
    sleep 60
  done
  if [ ! -s "$SEED123_CKPT" ]; then
    echo "seed123 final checkpoint is missing or empty: $SEED123_CKPT" >&2
    exit 1
  fi

  cd "$PROJECT"
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  export CUDA_VISIBLE_DEVICES=0
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export QWEN25_PATH
  export PYTHONPATH="$PROJECT:${LEROBOT_PROJECT:-/path/to/lerobot}/src"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export TOKENIZERS_PARALLELISM=false
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1

  python helper_scripts/export_lora_to_hf.py \
    --config configs/vla/v0_retrain/v0_200_15_seed123.yaml \
    --lora-checkpoint "$SEED123_CKPT" \
    --save-dir "$OUT123" \
    --overwrite

  python helper_scripts/export_lora_to_hf.py \
    --config configs/vla/v0_retrain/v0_200_15_seed7.yaml \
    --lora-checkpoint "$SEED7_CKPT" \
    --save-dir "$OUT7" \
    --overwrite

  (
    cd "$OUT123"
    sha256sum model-*.safetensors > SHA256SUMS.txt
  )
  (
    cd "$OUT7"
    sha256sum model-*.safetensors > SHA256SUMS.txt
  )

  du -sh "$OUT123" "$OUT7"
  df -h "$AUTODL_TMP"
  echo "==== finalize finished: $(date '+%F %T') ===="
} 2>&1 | tee -a "$REPORT"

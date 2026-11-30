#!/usr/bin/env bash
set -euo pipefail

OUTPUT_ROOT="${OUTPUT_ROOT:-/path/to/autodl-tmp/output}"
DEST_ROOT="${DEST_ROOT:-/path/to/autodl-tmp/v0_seed7_artifacts}"
DEST_HOST="${DEST_HOST:?set DEST_HOST to user@host:/optional/path}"
SSH_TRANSPORT="${SSH_TRANSPORT:-ssh}"

SOURCE="$OUTPUT_ROOT/v0_vla_seed7_lora_200_15/"
LOG="$SOURCE/train_launcher.log"
CHECKPOINT="$SOURCE/checkpoints/global_step_60000/lora_train_state.pt"

while ! grep -q "V0 LoRA training finished" "$LOG" 2>/dev/null; do
  sleep 60
done

if [ ! -s "$CHECKPOINT" ]; then
  echo "seed7 final checkpoint is missing or empty: $CHECKPOINT" >&2
  exit 1
fi

mkdir -p "$DEST_ROOT"
rsync -a --partial --timeout=300 \
  -e "$SSH_TRANSPORT" \
  "$SOURCE" \
  "$DEST_HOST:$DEST_ROOT/"

echo "seed7 artifacts copied at $(date '+%F %T')"

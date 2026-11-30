#!/usr/bin/env bash
set -u
OUT=/path/to/autodl-tmp/output/realman_7d_blocks_color_merged
CKPT_DIR="$OUT/checkpoints"
LOG="$OUT/train_screen.log"
SAVE_STEPS=2000
while true; do
  sleep 30
  [ -f "$LOG" ] || continue
  STEP=$(grep -oE 'Step [0-9]+/23400' "$LOG" | tail -1 | awk '{print $2}' | cut -d/ -f1)
  [ -n "${STEP:-}" ] || continue
  REM=$(( STEP % SAVE_STEPS ))
  # Leave the checkpoint usable for most of the interval, then free space just before the next save.
  if [ "$STEP" -gt 2100 ] && [ "$REM" -ge 1880 ]; then
    if [ -d "$CKPT_DIR" ]; then
      latest=$(find "$CKPT_DIR" -maxdepth 1 -type d -name 'global_step_*' | sort -V | tail -1)
      if [ -n "$latest" ]; then
        echo "[space_guard] step=$STEP removing previous checkpoint before next save: $latest" >> "$LOG"
        rm -rf "$latest"
      fi
    fi
  fi
  # Extra safety: if free space is low and a checkpoint exists, remove it before a save can fail.
  FREE_GB=$(df -Pk /path/to/autodl-tmp | awk 'NR==2 {print int($4/1024/1024)}')
  if [ "${FREE_GB:-0}" -lt 20 ] && [ -d "$CKPT_DIR" ]; then
    old=$(find "$CKPT_DIR" -maxdepth 1 -type d -name 'global_step_*' | sort -V | head -1)
    if [ -n "$old" ]; then
      echo "[space_guard] low disk ${FREE_GB}GB, removing: $old" >> "$LOG"
      rm -rf "$old"
    fi
  fi
done

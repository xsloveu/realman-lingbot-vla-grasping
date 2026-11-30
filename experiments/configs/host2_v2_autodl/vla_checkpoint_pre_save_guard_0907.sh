#!/usr/bin/env bash
set -u
OUT=/path/to/autodl-tmp/output/realman_7d_blocks_color_merged
LOG=$OUT/train_screen.log
CKPT_ROOT=$OUT/checkpoints
SAVE_STEPS=4000
FINAL_STEP=23400
PRE_SAVE_MARGIN=80
CHECK_INTERVAL=20
GUARD_LOG=$OUT/checkpoint_guard.log
mkdir -p "$CKPT_ROOT"
echo "[$(date '+%F %T')] safe guard started: save_steps=$SAVE_STEPS, only completed old checkpoints before next save" >> "$GUARD_LOG"

is_complete_ckpt() {
  local d="$1"
  find "$d" -name .metadata -type f -print -quit 2>/dev/null | grep -q .
}
latest_step() {
  if [ ! -f "$LOG" ]; then echo 0; return; fi
  grep -aoE 'Step [0-9]+/[0-9]+' "$LOG" | tail -n 1 | sed -E 's/Step ([0-9]+)\/.*/\1/'
}
next_save_for() {
  local step="$1"
  if [ "$step" -ge "$FINAL_STEP" ]; then echo "$FINAL_STEP"; return; fi
  local next=$(( ((step / SAVE_STEPS) + 1) * SAVE_STEPS ))
  if [ "$next" -gt "$FINAL_STEP" ]; then echo "$FINAL_STEP"; else echo "$next"; fi
}
while true; do
  step=$(latest_step)
  case "$step" in ''|*[!0-9]*) step=0;; esac
  next=$(next_save_for "$step")
  remain=$((next - step))
  if [ "$step" -gt 0 ] && [ "$remain" -le "$PRE_SAVE_MARGIN" ] && [ "$remain" -gt 0 ]; then
    for d in "$CKPT_ROOT"/global_step_*; do
      [ -d "$d" ] || continue
      base=$(basename "$d")
      n=${base#global_step_}
      case "$n" in ''|*[!0-9]*) continue;; esac
      if [ "$n" -lt "$next" ]; then
        if is_complete_ckpt "$d"; then
          echo "[$(date '+%F %T')] step=$step next=$next removing completed old checkpoint $d" >> "$GUARD_LOG"
          rm -rf -- "$d"
        else
          echo "[$(date '+%F %T')] step=$step skip incomplete checkpoint $d" >> "$GUARD_LOG"
        fi
      fi
    done
  fi
  sleep "$CHECK_INTERVAL"
done

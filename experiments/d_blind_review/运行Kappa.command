#!/bin/bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
COMPLETED="${COMPLETED_DIR:-$ROOT/completed_ratings}"
OUTPUT="${OUTPUT_DIR:-$ROOT/results}"
PYTHON="${PYTHON:-python3}"

R1=("$COMPLETED"/Rater1_完成_*.xlsx)
R2=("$COMPLETED"/Rater2_完成_*.xlsx)

if [ ! -f "${R1[0]}" ] || [ ! -f "${R2[0]}" ]; then
  echo "Place Rater1 and Rater2 completed workbooks in $COMPLETED"
  read -r -p "按回车关闭..."
  exit 1
fi

if [ "${#R1[@]}" -ne 1 ] || [ "${#R2[@]}" -ne 1 ]; then
  echo "Keep exactly one completed workbook per rater."
  read -r -p "按回车关闭..."
  exit 1
fi

"$PYTHON" "$ROOT/compute_kappa_from_workbooks.py" \
  --rater1 "${R1[0]}" \
  --rater2 "${R2[0]}" \
  --outdir "$OUTPUT"

echo
echo "Completed. Results: $OUTPUT"
read -r -p "按回车关闭..."

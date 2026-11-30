#!/usr/bin/env bash
set -euo pipefail
cd /path/to/lingbot-vla
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export PYTHONPATH=/path/to/lingbot-vla:/path/to/lerobot/src:${PYTHONPATH:-}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/path/to/autodl-tmp/hf_cache
export TRANSFORMERS_CACHE=/path/to/autodl-tmp/hf_cache
CKPT_DIR=/path/to/autodl-tmp/output/realman_7d_gripper/checkpoints/global_step_33150
HF_DIR=${CKPT_DIR}/hf_ckpt
ASSETS_DIR=/path/to/autodl-tmp/output/realman_7d_gripper/model_assets
CONFIG=/path/to/lingbot-vla/configs/vla/my_vla_task.yaml
if [ -d "$HF_DIR" ] && ls "$HF_DIR"/*.safetensors >/dev/null 2>&1; then
  echo "hf_ckpt already exists: $HF_DIR"
  du -sh "$HF_DIR"
  exit 0
fi
FREE_GB=$(df -Pk /path/to/autodl-tmp | awk 'NR==2 {print int($4/1024/1024)}')
echo "Data disk free before export: ${FREE_GB}GB"
if [ "$FREE_GB" -lt 10 ]; then
  echo "Not enough free space for hf_ckpt export. For inference only, remove optimizer shards first:"
  echo "  rm -rf ${CKPT_DIR}/optimizer"
  echo "Then rerun this script. This keeps model weights but removes optimizer resume state."
  exit 2
fi
python scripts/mereg_dcp_to_hf.py \
  --load-dir "$CKPT_DIR" \
  --save-dir "$HF_DIR" \
  --model_assets_dir "$ASSETS_DIR" \
  --ckpt-manager dcp \
  --training-config "$CONFIG"
du -sh "$HF_DIR"

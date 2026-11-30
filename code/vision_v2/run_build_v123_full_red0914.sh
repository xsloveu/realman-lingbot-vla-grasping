#!/usr/bin/env bash
set -euo pipefail
cd /path/to/robort_vla/code/lingbot-vla/v2_yolo_attention_client_package
source ~/miniconda3/etc/profile.d/conda.sh
conda activate yolo11
python build_v123_full_red0914.py --clean --conf 0.25 --gripper-carry 20 --device 0 2>&1 | tee logs/build_v123_full_red0914_0915.log

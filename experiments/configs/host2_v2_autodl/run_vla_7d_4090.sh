set -euo pipefail
cd /path/to/lingbot-vla
source /path/to/miniconda3/etc/profile.d/conda.sh
conda activate lingbotvla
export CUDA_VISIBLE_DEVICES=0
export MASTER_PORT=29538
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME=/path/to/autodl-tmp/hf_cache
export TRANSFORMERS_CACHE=/path/to/autodl-tmp/hf_cache
export WANDB_MODE=offline
export DISK_CHECK_PATH=/path/to/autodl-tmp
export MIN_FREE_DISK_GB=6
export MIN_GPU_FREE_MB=18000
export MIN_SWAP_FREE_GB=0
export MIN_RUNTIME_SWAP_FREE_GB=0
mkdir -p /path/to/autodl-tmp/output/realman_7d_gripper
exec > >(tee -a /path/to/autodl-tmp/output/realman_7d_gripper/train_screen.log) 2>&1
echo "===== VLA 7D training started at $(date '+%F %T') ====="
echo "Config: /path/to/lingbot-vla/configs/vla/my_vla_task.yaml"
echo "Output: /path/to/autodl-tmp/output/realman_7d_gripper"
df -h / /path/to/autodl-tmp || true
nvidia-smi || true
bash train.sh tasks/vla/train_lingbotvla.py ./configs/vla/my_vla_task.yaml
echo "===== VLA 7D training finished at $(date '+%F %T') ====="

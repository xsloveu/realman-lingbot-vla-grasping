#!/bin/bash

set -x

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONDA_SH="${CONDA_SH:-/path/to/miniconda3/etc/profile.d/conda.sh}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-lingbotvla}"

if [ "${SKIP_CONDA_ACTIVATE:-0}" != "1" ]; then
  if [ -z "${CONDA_PREFIX:-}" ] || [ "$(basename "${CONDA_PREFIX}")" != "${CONDA_ENV_NAME}" ]; then
    if [ ! -f "${CONDA_SH}" ]; then
      echo "Conda setup not found at ${CONDA_SH}. Activate ${CONDA_ENV_NAME} before running." >&2
      exit 2
    fi
    # shellcheck disable=SC1090
    source "${CONDA_SH}"
    conda activate "${CONDA_ENV_NAME}"
  fi
fi

LEROBOT_SRC="${PROJECT_ROOT}/../lerobot/src"
export PYTHONPATH="${PROJECT_ROOT}:${LEROBOT_SRC}${PYTHONPATH:+:${PYTHONPATH}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
mkdir -p "${MPLCONFIGDIR}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TOKENIZERS_PARALLELISM=false
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

PYTHON_BIN=$(command -v python3)
echo "Using Python: ${PYTHON_BIN}"
"${PYTHON_BIN}" - <<'PY'
import sys

required = ("torch", "deepdiff")
missing = []
for name in required:
    try:
        __import__(name)
    except Exception as exc:
        missing.append(f"{name} ({exc})")
if missing:
    raise SystemExit("Missing required packages in active Python: " + ", ".join(missing))
print("Python executable:", sys.executable)
PY

MIN_FREE_DISK_GB="${MIN_FREE_DISK_GB:-8}"
DISK_CHECK_PATH="${DISK_CHECK_PATH:-${PROJECT_ROOT}}"
FREE_DISK_GB=$(df -Pk "${DISK_CHECK_PATH}" | awk 'NR==2 {print int($4/1024/1024)}')
if [ "${FREE_DISK_GB}" -lt "${MIN_FREE_DISK_GB}" ]; then
  echo "Not enough disk space at ${DISK_CHECK_PATH}: ${FREE_DISK_GB}GB free, need at least ${MIN_FREE_DISK_GB}GB." >&2
  exit 3
fi
echo "Disk preflight OK at ${DISK_CHECK_PATH}: ${FREE_DISK_GB}GB free."

MIN_MEM_AVAILABLE_GB="${MIN_MEM_AVAILABLE_GB:-8}"
MIN_SWAP_FREE_GB="${MIN_SWAP_FREE_GB:-4}"
MEM_AVAILABLE_GB=$(awk '/MemAvailable/ {print int($2/1024/1024)}' /proc/meminfo)
SWAP_FREE_GB=$(awk '/SwapFree/ {print int($2/1024/1024)}' /proc/meminfo)
if [ "${MEM_AVAILABLE_GB}" -lt "${MIN_MEM_AVAILABLE_GB}" ] || [ "${SWAP_FREE_GB}" -lt "${MIN_SWAP_FREE_GB}" ]; then
  echo "Not enough host memory: MemAvailable=${MEM_AVAILABLE_GB}GB, SwapFree=${SWAP_FREE_GB}GB." >&2
  exit 4
fi
echo "Host memory preflight OK: MemAvailable=${MEM_AVAILABLE_GB}GB, SwapFree=${SWAP_FREE_GB}GB."

if [ -z "$CUDA_VISIBLE_DEVICES" ]; then
  NPROC_PER_NODE=$(nvidia-smi -L | wc -l)
else
  # 可见 GPU 数量
  NPROC_PER_NODE=$(echo $CUDA_VISIBLE_DEVICES | tr ',' '\n' | wc -l)
fi
echo "Using NPROC_PER_NODE=$NPROC_PER_NODE GPUs"
MIN_GPU_FREE_MB="${MIN_GPU_FREE_MB:-10000}"
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
  FIRST_GPU=$(echo "${CUDA_VISIBLE_DEVICES}" | cut -d',' -f1)
  GPU_FREE_MB=$(nvidia-smi --id="${FIRST_GPU}" --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
else
  GPU_FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
fi
if [ "${GPU_FREE_MB}" -lt "${MIN_GPU_FREE_MB}" ]; then
  echo "Not enough GPU memory: ${GPU_FREE_MB}MiB free, need at least ${MIN_GPU_FREE_MB}MiB." >&2
  exit 5
fi
echo "GPU memory preflight OK: ${GPU_FREE_MB}MiB free."

NNODES=${NNODES:=1}
NPROC_PER_NODE=${NPROC_PER_NODE:=$NPROC_PER_NODE}
NODE_RANK=${NODE_RANK:=0}
MASTER_ADDR=${MASTER_ADDR:=0.0.0.0}
MASTER_PORT=${MASTER_PORT:=62500}


"${PYTHON_BIN}" -m torch.distributed.run --nnodes=$NNODES --nproc-per-node $NPROC_PER_NODE --node-rank $NODE_RANK \
  --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT $@ 2>&1 | tee log.txt

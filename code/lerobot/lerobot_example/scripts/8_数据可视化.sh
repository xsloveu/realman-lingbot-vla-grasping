#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.scripts.visualize_dataset"
REPO_ID="xrobotics/record-test-01"
DATASET_PATH="G:\2510151422"
EPISODE=5

# 执行命令
python3 -m ${MODULE} \
    --repo-id=${REPO_ID} \
    --root=${DATASET_PATH} \
    --episode=${EPISODE}
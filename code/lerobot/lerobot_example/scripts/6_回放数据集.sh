#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.replay"
DATASET_PATH="dataset/2510151422"
REPO_ID="xrobotics/record-test-01"
EPISODE=5

# 执行命令
python3 -m ${MODULE} \
    --robot.type=koch_follower \
    --robot.port=${ROBOT_PORT} \
    --robot.id=${ROBOT_ID} \
    --dataset.repo_id=${REPO_ID} \
    --dataset.root=${DATASET_PATH} \
    --dataset.episode=${EPISODE}
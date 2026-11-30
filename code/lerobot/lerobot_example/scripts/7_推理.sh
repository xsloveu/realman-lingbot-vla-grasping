#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.inference"
DATETIME=$(date +%y%m%d%H%M)
REPO_ID="xrobotics/eval_record-test-${DATETIME:2:8}${DATETIME:10:4}"
POLICY_PATH="/d/develop/last/pretrained_model"

# 执行命令
python3 -m ${MODULE} \
    --robot.type=koch_follower \
    --robot.port=${ROBOT_PORT} \
    --robot.id=${ROBOT_ID} \
    --robot.cameras="{front: {type: opencv, index_or_path: ${FRONT_CAM_ID}, width: 640, height: 480, fps: 30}, op: {type: opencv, index_or_path: ${TOP_CAM_ID}, width: 640, height: 480, fps: 30}}" \
    --policy.path=${POLICY_PATH} \
    --policy.device=cpu \
    --dataset.repo_id=${REPO_ID} \
    --dataset.single_task="Grab the cube" \
    --dataset.push_to_hub=false \
    --dataset.episode_time_s=180
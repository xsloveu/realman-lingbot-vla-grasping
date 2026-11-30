#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.record"
DATETIME=$(date +%y%m%d%H%M)
DATASET_PATH="dataset/${DATETIME}"
REPO_ID="xrobotics/record-test-${DATETIME}"

# 执行命令
python3 -m ${MODULE} \
    --teleop.type=koch_leader \
    --teleop.port=${ROBOT_PORT} \
    --teleop.id=${ROBOT_ID} \
    --robot.type=koch_follower \
    --robot.port=${ROBOT_PORT} \
    --robot.id=${ROBOT_ID} \
    --robot.cameras="{front: {type: opencv, index_or_path: ${FRONT_CAM_ID}, width: 640, height: 480, fps: 30}}" \
    --dataset.repo_id=${REPO_ID} \
    --dataset.root=${DATASET_PATH} \
    --dataset.num_episodes=40 \
    --dataset.single_task="Grab the cube" \
    --dataset.fps=20 \
    --dataset.push_to_hub=false \
    --dataset.episode_time_s=180 \
    --dataset.reset_time_s=30 \
    --resume=true
#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.teleoperate"

# 执行命令
python3 -m ${MODULE} \
    --teleop.type=koch_leader \
    --teleop.port=${ROBOT_PORT} \
    --teleop.id=${ROBOT_ID} \
    --robot.type=koch_follower \
    --robot.port=${ROBOT_PORT} \
    --robot.id=${ROBOT_ID} \
    --robot.cameras="{front: {type: opencv, index_or_path: ${FRONT_CAM_ID}, width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: ${TOP_CAM_ID}, width: 640, height: 480, fps: 30}}" \
    --display_data=false \
    --teleop_time_s=180
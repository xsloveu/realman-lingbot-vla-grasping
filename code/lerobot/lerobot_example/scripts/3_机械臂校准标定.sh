#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.calibrate"

# 执行命令
python3 -m ${MODULE} \
    --teleop.type=koch_leader \
    --teleop.port=${TELEOP_PORT} \
    --teleop.id=${TELEOP_ID} \
    --robot.type=koch_follower \
    --robot.port=${ROBOT_PORT} \
    --robot.id=${ROBOT_ID}
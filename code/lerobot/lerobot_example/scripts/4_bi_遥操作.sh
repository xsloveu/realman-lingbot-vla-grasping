#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.teleoperate"
LEFT_ROBO_PORT="/dev/ttyACM1"  # 假设左臂端口为 /dev/ttyACM0
RIGHT_ROBO_PORT="/dev/ttyACM2"  # 假设右臂端口为 /dev/ttyACM1
LEFT_TELE_PORT="/dev/ttyACM5"  # 假设左臂端口为 /dev/ttyACM2
RIGHT_TELE_PORT="/dev/ttyACM4"  # 假设右臂端口为 /dev/ttyACM3
# 执行命令
python3 -m ${MODULE} \
    --use_ee_control=true \
    --teleop.type=bi_koch_leader \
    --teleop.left_arm_port=${LEFT_TELE_PORT} \
    --teleop.right_arm_port=${RIGHT_TELE_PORT} \
    --teleop.id=bi_koch_leader \
    --teleop.use_degrees=true \
    --robot.type=bi_so100_follower \
    --robot.left_arm_port=${LEFT_ROBO_PORT} \
    --robot.right_arm_port=${RIGHT_ROBO_PORT} \
    --robot.id=my_xlerobot \
    # --robot.cameras="{front: {type: opencv, index_or_path: ${FRONT_CAM_ID}, width: 640, height: 480, fps: 30}, top: {type: opencv, index_or_path: ${TOP_CAM_ID}, width: 640, height: 480, fps: 30}}" \
    --display_data=false \
    --teleop_time_s=180

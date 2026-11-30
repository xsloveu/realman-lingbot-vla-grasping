#!/bin/bash

# 导入参数配置
source "$(dirname "$0")/params.sh"

# 设置固定参数
MODULE="lerobot.calibrate"
LEFT_ROBO_PORT="/dev/ttyACM1"  # 假设左臂端口为 /dev/ttyACM0
RIGHT_ROBO_PORT="/dev/ttyACM0"  # 假设右臂端口为 /dev/ttyACM1
LEFT_ARM_PORT="/dev/ttyACM2"  # 假设左臂端口为 /dev/ttyACM2  主1
RIGHT_ARM_PORT="/dev/ttyACM3"  # 假设右臂端口为 /dev/ttyACM3  主2

# 执行命令
python3 -m ${MODULE} \
    --teleop.type=bi_koch_leader \
    --teleop.left_arm_port=${LEFT_ARM_PORT} \
    --teleop.right_arm_port=${RIGHT_ARM_PORT} \
    --teleop.id=bi_koch_leader \
    # --robot.type=bi_so100_follower \
    # --robot.left_arm_port=${LEFT_ROBO_PORT} \
    # --robot.right_arm_port=${RIGHT_ROBO_PORT} \
    # --robot.id=my_xlerobot \

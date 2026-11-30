# 硬件参数配置表
# 当前推荐方案：RealMan + Intel RealSense D435i，单臂数据采集。

import os


REALMAN_IP = os.environ.get("REALMAN_IP", "192.168.1.18")
REALMAN_PORT = int(os.environ.get("REALMAN_PORT", "8080"))
REALMAN_LEVEL = 3
REALMAN_THREAD_MODE = 2
REALMAN_STATE_SOURCE = "joint_deg"  # joint_deg / joint_rad / pose

REALSENSE_SERIAL = os.environ.get("REALSENSE_SERIAL", "")
REALSENSE_WIDTH = int(os.environ.get("REALSENSE_WIDTH", "640"))
REALSENSE_HEIGHT = int(os.environ.get("REALSENSE_HEIGHT", "480"))
REALSENSE_FPS = int(os.environ.get("REALSENSE_FPS", "30"))
REALSENSE_CAMERA_NAME = os.environ.get("REALSENSE_CAMERA_NAME", "front")

DATASET_REPO_ID = "local/realman-realsense"
DATASET_TASK = "Grab the cube"
DATASET_NUM_EPISODES = 5
DATASET_EPISODE_TIME_S = 20
DATASET_RESET_TIME_S = 10
DATASET_FPS = 20

# Changingtek servo-stepper gripper (Modbus RTU over RS-485/USB).
# Use check_changingtek_gripper.py to confirm the actual Linux port.
GRIPPER_SOURCE = os.environ.get("GRIPPER_SOURCE", "gripper_file")
CHANGINGTEK_GRIPPER_PORT = os.environ.get("CHANGINGTEK_GRIPPER_PORT", "/dev/ttyUSB0")
CHANGINGTEK_GRIPPER_SLAVE_ID = 1
CHANGINGTEK_GRIPPER_BAUDRATE = 115200
CHANGINGTEK_GRIPPER_TIMEOUT = 0.2
GRIPPER_COMMAND_FILE = os.environ.get("GRIPPER_COMMAND_FILE", "/tmp/realman_gripper_target.txt")

# Changingtek gripper connected through the RealMan tool-end RS485 port.
# 1 = tool-end RS485, 0 = controller RS485.
REALMAN_GRIPPER_MODBUS_PORT = 1
REALMAN_GRIPPER_MODBUS_TIMEOUT_100MS = 5

# 以下是原 LeRobot 串口机械臂参数。RealMan 方案不会使用这些端口。
# 单臂主从配置
TELEOP_PORT   = 'COM4'       # 主臂端口号
TELEOP_ID     = 'leader1'    # 主臂名称(用于和校准文件匹配)
ROBOT_PORT    = 'COM5'       # 从臂端口号
ROBOT_ID      = 'follower1'  # 从臂名称(用于和校准文件匹配)

# 双主臂、双从臂配置
LEFT_TELEOP_PORT  = 'COM27'    # 左主臂端口号
LEFT_TELEOP_ID    = 'leader_left'  # 左主臂名称
RIGHT_TELEOP_PORT = 'COM6'    # 右主臂端口号
RIGHT_TELEOP_ID   = 'leader_right' # 右主臂名称
LEFT_ROBOT_PORT   = 'COM7'    # 左从臂端口号
LEFT_ROBOT_ID     = 'follower_left'  # 左从臂名称
RIGHT_ROBOT_PORT  = 'COM8'    # 右从臂端口号
RIGHT_ROBOT_ID    = 'follower_right' # 右从臂名称

FRONT_CAM_ID  = 1            # 前视相机端口号
TOP_CAM_ID    = 2            # 顶置相机端口号，保留给原 OpenCV 方案
LEFT_WRIST_CAM_ID    = 0            # 左手腕相机端口号
RIGHT_WRIST_CAM_ID   = 3            # 右手腕相机端口号

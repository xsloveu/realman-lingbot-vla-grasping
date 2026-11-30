# 硬件参数配置表
# 单臂主从配置
TELEOP_PORT   = 'COM4'       # 主臂端口号
TELEOP_ID     = 'leader1'    # 主臂名称(用于和校准文件匹配)
ROBOT_PORT    = 'COM5'       # 从臂端口号
ROBOT_ID      = 'follower1'  # 从臂名称(用于和校准文件匹配)

# 双主臂、双从臂配置
LEFT_TELEOP_PORT  = 'COM13'    # 左主臂端口号
LEFT_TELEOP_ID    = 'leader_left'  # 左主臂名称
RIGHT_TELEOP_PORT = 'COM14'    # 右主臂端口号
RIGHT_TELEOP_ID   = 'leader_right' # 右主臂名称
LEFT_ROBOT_PORT   = 'COM15'    # 左从臂端口号
LEFT_ROBOT_ID     = 'follower_left'  # 左从臂名称
RIGHT_ROBOT_PORT  = 'COM16'    # 右从臂端口号
RIGHT_ROBOT_ID    = 'follower_right' # 右从臂名称

FRONT_CAM_ID  = 3            # 前视相机端口号
LEFT_WRIST_CAM_ID    = 2            # 左手腕相机端口号
RIGHT_WRIST_CAM_ID   = 1            # 右手腕相机端口号
from scripts.cli_utils import run_command
from sys import executable as PYTHON
from scripts.Params import *
MODULE="lerobot.teleoperate"
run_command([PYTHON,'-m',MODULE,
            '--teleop.type=bi_so102_leader',
            f'--teleop.left_arm_port={LEFT_TELEOP_PORT}',
            f'--teleop.left_arm_id={LEFT_TELEOP_ID}',
            f'--teleop.right_arm_port={RIGHT_TELEOP_PORT}',
            f'--teleop.right_arm_id={RIGHT_TELEOP_ID}',
            '--robot.type=bi_so102_follower',
            f'--robot.left_arm_port={LEFT_ROBOT_PORT}',
            f'--robot.left_arm_id={LEFT_ROBOT_ID}',
            f'--robot.right_arm_port={RIGHT_ROBOT_PORT}',
            f'--robot.right_arm_id={RIGHT_ROBOT_ID}',
            f'--robot.head_use_degrees=True', # 头部舵机使用角度制
            f'--robot.head_pitch_id=9', # 头部俯仰舵机ID
            f'--robot.head_yaw_id=8',   # 头部偏航
            f'--robot.head_pitch_init_deg=30', # 头部俯仰初始角度
            f'--robot.head_yaw_init_deg=0',   # 头部偏航初始角度
            # 定义机器人相机参数
            f'--robot.cameras={{top: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}}, \
                                left_wrist: {{type: opencv, index_or_path: {LEFT_WRIST_CAM_ID}, width: 640, height: 480, fps: 30}}, \
                                right_wrist: {{type: opencv, index_or_path: {RIGHT_WRIST_CAM_ID}, width: 640, height: 480, fps: 30}}}}',
            '--teleop_time_s=1800',#时间到自动结束或按ESC退出
            '--display_data=true' #显示 Teleop 和 Robot 的状态数据
            # '--use_ee_control=False' #使用末端位置控制
            ],new_window=True)

'''Example:
python -m lerobot.teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
    --robot.id=black \
    --teleop.type=so101_leader \
    --teleop.port=/dev/tty.usbmodem58760431551 \
    --teleop.id=blue \
    --display_data=true
'''
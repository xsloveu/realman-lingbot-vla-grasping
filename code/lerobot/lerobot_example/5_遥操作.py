from scripts.cli_utils import run_command
from sys import executable as PYTHON
from scripts.Params import *
MODULE="lerobot.teleoperate"
run_command([PYTHON,'-m',MODULE,
            '--teleop.type=koch_leader',
            f'--teleop.port={TELEOP_PORT}',
            f'--teleop.id={TELEOP_ID}',
            '--robot.type=koch_follower',
            f'--robot.port={ROBOT_PORT}',
            f'--robot.id={ROBOT_ID}',
            # 定义机器人相机参数
            f'--robot.cameras={{front: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}},top: {{type: opencv, index_or_path: {TOP_CAM_ID}, width: 640, height: 480, fps: 30}}}}',
            '--display_data=True', #开启或关闭数据可视化
            '--teleop_time_s=180'#60秒自动结束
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
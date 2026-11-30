from scripts.cli_utils import run_command
from sys import executable as PYTHON
from time import strftime
from pathlib import Path
from scripts.Params import *
MODULE = "lerobot.record"  # 调用数据采集工具
DATASET_PATH = Path('dataset') / strftime('%y%m%d%H%M%S')  # 自动生成数据集保存路径，用日期时间命名
# DATASET_PATH = Path('dataset') / strftime('260524160627')  # 使用指定的路径
REPO_ID = 'chocorobot/bi-record-test-02'  # 自定义数据集名称，使用本地数据时可任意
run_command([PYTHON, '-m', MODULE,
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
            # 定义机器人相机参数（1 顶置 + 2 手腕）
            f'--robot.cameras={{top: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}}, \
                                left_wrist: {{type: opencv, index_or_path: {LEFT_WRIST_CAM_ID}, width: 640, height: 480, fps: 30}}, \
                                right_wrist: {{type: opencv, index_or_path: {RIGHT_WRIST_CAM_ID}, width: 640, height: 480, fps: 30}}}}',
            f'--dataset.repo_id={REPO_ID}',  # 自定义的数据集名称
            f'--dataset.root={DATASET_PATH}',
            '--dataset.num_episodes=80',  # 采集的轮数
            '--dataset.single_task="pick up a tape and put it into a drawer"',  # 自定义的任务描述
            '--dataset.fps=30',
            '--dataset.push_to_hub=false',  # 是否将数据集上传到Hugging Face Hub
            '--dataset.episode_time_s=60',  # 每轮采集的时间，单位秒
            '--dataset.reset_time_s=30',  # 每轮采集之间的休息时间，单位秒
        #  '--display_data=true',  # 采集过程中显示 Teleop 和 Robot 的状态数据
            '--resume=false',  # 是否在之前的数据集中继续,
            '--dataset.video_encoding_batch_size=80' #采多少条数据进行一次视频编码
            ], new_window=True)

'''Example
python -m lerobot.record \
    --teleop.type=bi_so102_leader \
    --teleop.left_arm_port=/dev/tty.usbmodem58760431551 \
    --teleop.left_arm_id=blue \
    --teleop.right_arm_port=/dev/tty.usbmodem58760431552 \
    --teleop.right_arm_id=green \
    --robot.type=bi_so102_follower \
    --robot.left_arm_port=/dev/tty.usbmodem58760431541 \
    --robot.left_arm_id=black \
    --robot.right_arm_port=/dev/tty.usbmodem58760431542 \
    --robot.right_arm_id=red \
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --dataset.repo_id=xrobotics/bi-record-test \
    --dataset.num_episodes=40 \
    --dataset.single_task="Dual arm manipulation" \
    --dataset.fps=20 \
    --dataset.episode_time_s=30 \
    --dataset.reset_time_s=30 \
    --resume=false
'''

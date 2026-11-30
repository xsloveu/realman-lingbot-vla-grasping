from scripts.cli_utils import run_command
from sys import executable as PYTHON
from time import strftime
from pathlib import Path
from scripts.Params import *
MODULE="lerobot.record" #调用数据采集工具
DATASET_PATH=Path('dataset')/strftime('%y%m%d%H%M')  #自动生成数据集保存路径，用日期时间命名
REPO_ID='xrobotics/record-test-01'   #自定义数据集名称，使用本地数据时可任意
run_command([PYTHON,'-m',MODULE,
            '--teleop.type=koch_leader',
            f'--teleop.port={TELEOP_PORT}',
            f'--teleop.id={TELEOP_ID}',
            '--robot.type=koch_follower',
            f'--robot.port={ROBOT_PORT}',
            f'--robot.id={ROBOT_ID}',
            # 定义机器人相机参数
            f'--robot.cameras={{front: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}},top: {{type: opencv, index_or_path: {TOP_CAM_ID}, width: 640, height: 480, fps: 30}}}}',
            f'--dataset.repo_id={REPO_ID}', #自定义的数据集名称
            f'--dataset.root={DATASET_PATH}',
            '--dataset.num_episodes=40', #采集的轮数
            '--dataset.single_task="Grab the cube"', #自定义的任务描述
            '--dataset.fps=20',
            '--dataset.push_to_hub=false', #是否将数据集上传到Hugging Face Hub
            '--dataset.episode_time_s=30', #每轮采集的时间，单位秒
            '--dataset.reset_time_s=30', #每轮采集之间的休息时间，单位秒
            '--resume=false' #是否在之前的数据集中继续
            ],new_window=True)

'''Example
python -m lerobot.record \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{laptop: {type: opencv, camera_index: 0, width: 640, height: 480}}" \
    --robot.id=black \
    --dataset.repo_id=aliberts/record-test \
    --dataset.num_episodes=2 \
    --dataset.single_task="Grab the cube" \
    # <- Teleop optional if you want to teleoperate to record or in between episodes with a policy \
    # --teleop.type=so100_leader \
    # --teleop.port=/dev/tty.usbmodem58760431551 \
    # --teleop.id=blue \
    # <- Policy optional if you want to record with a policy \
    # --policy.path=${HF_USER}/my_policy \
'''
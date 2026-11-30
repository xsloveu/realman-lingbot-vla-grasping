from scripts.cli_utils import run_command
from sys import executable as PYTHON
from pathlib import Path
from scripts.Params import *
MODULE="lerobot.replay"              #调用回放工具
DATASET_PATH=Path('dataset')/'2510151422' #指定回放数据集的路径
REPO_ID='xrobotics/record-test-01'   #自定义数据集名称，使用本地数据时可任意
episode=5                            #指定回放数据集中的第几轮
run_command([PYTHON,'-m',MODULE,
            '--robot.type=koch_follower',
            f'--robot.port={ROBOT_PORT}',
            f'--robot.id={ROBOT_ID}',
            f'--dataset.repo_id={REPO_ID}', #自定义的数据集名称
            f'--dataset.root={DATASET_PATH}',
            f'--dataset.episode={episode}', #回放数据集中的第几轮
            ],new_window=True)

'''Example
python -m lerobot.replay \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.id=black \
    --dataset.repo_id=aliberts/record-test \
    --dataset.episode=2
'''
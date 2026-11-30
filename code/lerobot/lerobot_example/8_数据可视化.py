from scripts.cli_utils import run_command
from sys import executable as PYTHON
from time import strftime
from pathlib import Path
from scripts.Params import *
MODULE="lerobot.scripts.visualize_dataset"     #调用数据可视化工具
DATASET_PATH=Path(r'G:\2510151422').absolute() #指定回放数据集的路径
REPO_ID='xrobotics/record-test-01'   #自定义数据集名称，使用本地数据时可任意
episode=5                            #指定回放数据集中的第几轮
run_command([PYTHON,'-m',MODULE,
            f'--repo-id={REPO_ID}', #自定义的数据集名称
            f'--root={DATASET_PATH}',
            f'--episode={episode}', #回放数据集中的第几轮
            ],new_window=True)

'''Example
python -m lerobot.replay \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.id=black \
    --dataset.repo_id=aliberts/record-test \
    --dataset.episode=2
'''


from scripts.cli_utils import run_command
from sys import executable as PYTHON
from time import strftime
from pathlib import Path
from scripts.Params import *
MODULE="lerobot.scripts.train" #调用数据采集工具(推理与采集数据为同一个工具)
DATASET_REPO_ID='xrobotics/record-test'
DATASET_PATH=Path(r'G:\2510151422') #指定训练用的数据集的路径
POLICY_REPO_ID='xrobotics/my_first_act_policy'
POLICY_OUTPUT_PATH=Path(r'E:/outputs/train') #自定义训练得到的策略权重文件保存路径
run_command([PYTHON,'-m',MODULE,
            f'--dataset.repo_id={DATASET_REPO_ID}', #数据集名称
            f'--dataset.root={DATASET_PATH}',
            f'--policy.type=act', #策略类型
            '--policy.device=cpu', #指定训练使用的设备，可选cpu或cuda
#             f'--policy.repo_id={POLICY_REPO_ID}', 
            '--policy.push_to_hub=false',
            f'--output_dir={POLICY_OUTPUT_PATH}',
            '--job_name=act_koch_test',
            '--steps=1', #训练的步数，实际训练时建议10w步起
            '--resume=false' #是否在之前的结果上继续训练
            ],new_window=True)

'''
TrainPipelineConfig:

  --output_dir [Path]   Set `dir` to where you would like to save all of the run outputs. If you run another training
                        session with the same value for `dir` its contents will be overwritten unless you set `resume`
                        to true. (default: None)
  --job_name [str]
  --resume bool         Set `resume` to true to resume a previous run. In order for this to work, you will need to
                        make sure `dir` is the directory of an existing run with at least one checkpoint in it. Note
                        that when resuming a run, the default behavior is to use the configuration from the
                        checkpoint, regardless of what's provided with the training command at the time of resumption.
                        (default: False)
  --seed [int]          `seed` is used for training (eg: model initialization, dataset shuffling) AND for the
                        evaluation environments. (default: 1000)
  --num_workers int     Number of workers for the dataloader. (default: 4)
  --batch_size int
  --steps int
  --eval_freq int
  --log_freq int
  --save_checkpoint bool
  --save_freq int       Checkpoint is saved every `save_freq` training iterations and after the last training step.
                        (default: 20000)
  --use_policy_training_preset bool
'''
from scripts.cli_utils import run_command
from sys import executable as PYTHON
from time import strftime
from pathlib import Path
from scripts.Params import *
MODULE="lerobot.inference" #调用推理工具
REPO_ID='xrobotics/eval_record-test-'+strftime('%y%m%d%H%M')
POLICY_PATH=Path(r'D:\develop\last\pretrained_model') #自定义训练得到的策略权重文件路径
run_command([PYTHON,'-m',MODULE,
            '--robot.type=koch_follower',
            f'--robot.port={ROBOT_PORT}',
            f'--robot.id={ROBOT_ID}',
#             '--teleop.type=koch_leader',
#             f'--teleop.port={TELEOP_PORT}',
#             f'--teleop.id={TELEOP_ID}',
            # 定义机器人相机参数
            f'--robot.cameras={{front: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}},\
                                top: {{type: opencv, index_or_path: {TOP_CAM_ID}, width: 640, height: 480, fps: 30}}}}',
            f'--policy.path={POLICY_PATH}', #自定义的策略路径
            '--policy.device=cpu', #指定策略运行的设备，可选cpu或cuda
             f'--dataset.repo_id={REPO_ID}', #自定义的数据集名称
#             f'--dataset.root={DATASET_PATH}',
            '--dataset.single_task="Grab the cube"', 
            '--dataset.push_to_hub=false',
            '--dataset.episode_time_s=180', #推理持续的时间，单位秒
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

ACT policy附加参数
ACTConfig ['policy']:
    --policy.n_obs_steps int
    --policy.normalization_mapping Dict
    --policy.input_features Dict
    --policy.output_features Dict
    --policy.device [str]
                            cuda | cpu | mp (default: None)
    --policy.use_amp bool
                            `use_amp` determines whether to use Automatic Mixed Precision (AMP) for training and
                            evaluation. With AMP, automatic gradient scaling is used. (default: False)
    --policy.push_to_hub bool
    --policy.repo_id [str]
    --policy.private [bool]
                            Upload on private repository on the Hugging Face hub. (default: None)
    --policy.tags [List]  Add tags to your policy on the hub. (default: None)
    --policy.license [str]
                            Add tags to your policy on the hub. (default: None)
    --policy.chunk_size int
    --policy.n_action_steps int
    --policy.vision_backbone str
    --policy.pretrained_backbone_weights [str]
    --policy.replace_final_stride_with_dilation int
    --policy.pre_norm bool
    --policy.dim_model int
    --policy.n_heads int
    --policy.dim_feedforward int
    --policy.feedforward_activation str
    --policy.n_encoder_layers int
    --policy.n_decoder_layers int
    --policy.use_vae bool
    --policy.latent_dim int
    --policy.n_vae_encoder_layers int
    --policy.temporal_ensemble_coeff [float]
    --policy.dropout float
    --policy.kl_weight float
    --policy.optimizer_lr float Training preset (default: 1e-05)
    --policy.optimizer_weight_decay float
    --policy.optimizer_lr_backbone float
'''
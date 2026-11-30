import os
from scripts.cli_utils import run_command
from sys import executable as PYTHON
from pathlib import Path
from scripts.Params import *

# LingBot-VLA 推理入口脚本
# 基于 lerobot_robot_client.py，通过 WebSocket 连接 LingBot-VLA 推理服务器进行实时推理控制

SCRIPT_PATH = Path(__file__).parent / "scripts" / "lerobot_robot_client.py"

# ==================== 机器人硬件配置（从 Params.py 导入） ====================
# 单臂机器人配置示例（如使用 so100_follower / koch_follower 等，请取消下方注释并注释掉双臂配置）
# ROBOT_TYPE = "so100_follower"
# ROBOT_PORT_CFG = f'--robot.port={ROBOT_PORT}'
# ROBOT_ID_CFG = f'--robot.id={ROBOT_ID}'

# 双臂机器人配置示例（bi_so102_follower / bi_so100_follower / bi_so101_follower 等）
ROBOT_TYPE = "bi_so102_follower"
ROBOT_LEFT_ARM_PORT = f'--robot.left_arm_port={LEFT_ROBOT_PORT}'
ROBOT_LEFT_ARM_ID = f'--robot.left_arm_id={LEFT_ROBOT_ID}'
ROBOT_RIGHT_ARM_PORT = f'--robot.right_arm_port={RIGHT_ROBOT_PORT}'
ROBOT_RIGHT_ARM_ID = f'--robot.right_arm_id={RIGHT_ROBOT_ID}'

# ==================== 推理服务器配置 ====================
# 服务器使用 HTTPS，对应 WebSocket 应使用 wss://
SERVER_HOST = os.environ.get("LINGBOT_SERVER_HOST", "ws://127.0.0.1")
SERVER_PORT = int(os.environ.get("LINGBOT_SERVER_PORT", "8006"))
SERVER_PATH = ""          # WebSocket 端点路径，如服务器要求特定路径请填写，例如: "ws" 或 "infer"
USE_SSL = SERVER_HOST.startswith("wss://")

# ==================== LingBot-VLA 配置 ====================
ROBOT_CONFIG_NAME = "bi_so102"      # configs/robot_configs/<name>.yaml
ACTIONS_PER_CHUNK = 25              # 每块推理动作数（对应 LingBot-VLA 的 --use_length）
FPS = 15                            # 控制循环频率 (Hz)
TASK = "pick up a tape and put it into a drawer"       # 自然语言任务指令

# ==================== RTC (Real-Time Chunking) 配置 ====================
# RTC 用于让机器人动作更平滑流畅，默认开启。如关闭则回退到传统固定阈值模式。
RTC_ENABLED = True
RTC_LOOKAHEAD_RATIO = 0.4           # 触发比例：剩余动作 <= 40% chunk 时触发下一次推理（越高越提前）
RTC_BLEND_STEPS = 5                 # chunk 重叠区渐进混合步数（0 = 关闭混合）
RTC_ACTION_EMA_ALPHA = 0.4          # 执行层 EMA 平滑因子（0=极平滑，1=无平滑）
RTC_SAFETY_MARGIN_STEPS = 2         # 安全余量步数
RTC_LATENCY_WINDOW = 5              # 推理延迟滑动窗口大小

# ==================== 相机配置 ====================
# 单前视相机配置示例（单臂场景）
# CAMERAS = (
#     f'{{front: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}}}}'
# )

# 双臂相机配置示例（顶置 + 左右手腕相机，参考 6_2_双臂数据采集.py）
CAMERAS = (
    f'{{observation.images.top: {{type: opencv, index_or_path: {FRONT_CAM_ID}, width: 640, height: 480, fps: 30}},'
    f' observation.images.left_wrist: {{type: opencv, index_or_path: {LEFT_WRIST_CAM_ID}, width: 640, height: 480, fps: 30}},'
    f' observation.images.right_wrist: {{type: opencv, index_or_path: {RIGHT_WRIST_CAM_ID}, width: 640, height: 480, fps: 30}}}}'
)

# ==================== 启动推理 ====================
# 根据单臂/双臂选择不同的命令参数
if ROBOT_TYPE.startswith("bi_"):
    # 双臂机器人参数
    robot_args = [
        f'--robot.type={ROBOT_TYPE}',
        ROBOT_LEFT_ARM_PORT,
        ROBOT_LEFT_ARM_ID,
        ROBOT_RIGHT_ARM_PORT,
        ROBOT_RIGHT_ARM_ID,
    ]
else:
    # 单臂机器人参数
    robot_args = [
        f'--robot.type={ROBOT_TYPE}',
        f'--robot.port={ROBOT_PORT}',
        f'--robot.id={ROBOT_ID}',
    ]

run_command([
    PYTHON,
    str(SCRIPT_PATH),
    *robot_args,
    f'--robot.cameras={CAMERAS}',
    f'--task={TASK}',
    f'--server_host={SERVER_HOST}',
    f'--server_port={SERVER_PORT}',
    f'--server_path={SERVER_PATH}',
    f'--use_ssl={USE_SSL}',
    f'--robot_config_name={ROBOT_CONFIG_NAME}',
    f'--actions_per_chunk={ACTIONS_PER_CHUNK}',
    f'--fps={FPS}',
    '--aggregate_fn_name=conservative',
    '--chunk_size_threshold=0.6',      # RTC 关闭时生效的固定阈值
    '--debug_visualize_queue_size=true',
    # RTC 参数
    f'--rtc_enabled={RTC_ENABLED}',
    f'--rtc_lookahead_ratio={RTC_LOOKAHEAD_RATIO}',
    f'--rtc_blend_steps={RTC_BLEND_STEPS}',
    f'--rtc_action_ema_alpha={RTC_ACTION_EMA_ALPHA}',
    f'--rtc_safety_margin_steps={RTC_SAFETY_MARGIN_STEPS}',
    f'--rtc_latency_window={RTC_LATENCY_WINDOW}',
], new_window=True)

'''
Example:
python lerobot_example/lingbot-vla推理.py

LingBot-VLA RobotClient 附加参数说明
LingBotVLARobotClientConfig:
    --task str
                            自然语言任务指令 (default: "")
    --server_host str
                            WebSocket 推理服务器地址 (default: "localhost")
    --server_port int
                            WebSocket 推理服务器端口 (default: 8006)
    --robot_config_name str
                            机器人配置文件名，对应 configs/robot_configs/<name>.yaml (default: "robotwin")
    --actions_per_chunk int
                            每次推理返回的动作块大小 (default: 25)
    --fps int
                            控制循环频率 Hz (default: 30)
    --chunk_size_threshold float
                            动作队列阈值，当 queue_size/chunk_size > threshold 时暂停发送新观测 (default: 0.5)
    --aggregate_fn_name str
                            重叠动作聚合策略: weighted_average | latest_only | average | conservative (default: "latest_only")
    --action_output_keys List[str]
                            动作输出键顺序，用于将 LingBot-VLA 输出拼接为平坦动作向量
                            示例: ['action.arm.position', 'action.gripper.position']
    --debug_visualize_queue_size bool
                            停止后可视化动作队列大小变化 (default: False)

双臂机器人额外参数（bi_so102_follower 等）:
    --robot.left_arm_port str     左臂串口
    --robot.left_arm_id str       左臂ID
    --robot.right_arm_port str    右臂串口
    --robot.right_arm_id str      右臂ID

RTC (Real-Time Chunking) 参数:
    --rtc_enabled bool            启用 RTC 平滑模式 (default: True)
    --rtc_lookahead_ratio float   自适应触发比例 [0,1]，越低越提前 (default: 0.4)
    --rtc_blend_steps int         chunk 重叠区混合步数 (default: 5)
    --rtc_action_ema_alpha float  执行层 EMA 平滑因子 [0,1] (default: 0.3)
    --rtc_safety_margin_steps int 安全余量步数 (default: 2)
    --rtc_latency_window int      延迟滑动窗口大小 (default: 5)
'''

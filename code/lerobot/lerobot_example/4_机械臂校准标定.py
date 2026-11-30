from scripts.cli_utils import run_command
from sys import executable as PYTHON
import argparse
from scripts.Params import *

MODULE = "lerobot.calibrate"

# ==============================
# 标定对象配置
# ==============================
# 默认标定对象，修改这一行即可切换
# 可选值：
#   单臂："leader" / "follower"
#   双臂："left_leader" / "right_leader" / "left_follower" / "right_follower"
DEFAULT_TARGET = "left_follower"

TARGETS = {
    # 单臂主从
    "leader":   {"type": "so102_leader",  "port": TELEOP_PORT,  "id": TELEOP_ID},
    "follower": {"type": "so102_follower", "port": ROBOT_PORT,   "id": ROBOT_ID},
    # 双臂主从
    "left_leader":    {"type": "so102_leader",   "port": LEFT_TELEOP_PORT,  "id": LEFT_TELEOP_ID},
    "right_leader":   {"type": "so102_leader",   "port": RIGHT_TELEOP_PORT, "id": RIGHT_TELEOP_ID},
    "left_follower":  {"type": "so102_follower", "port": LEFT_ROBOT_PORT,   "id": LEFT_ROBOT_ID},
    "right_follower": {"type": "so102_follower", "port": RIGHT_ROBOT_PORT,  "id": RIGHT_ROBOT_ID},
}


def build_command(target: str):
    """根据标定对象构建命令行参数"""
    cfg = TARGETS.get(target)
    if cfg is None:
        raise ValueError(
            f"未知标定对象: {target}\n"
            f"可选值: {', '.join(TARGETS.keys())}"
        )

    # 主臂使用 --teleop.*，从臂使用 --robot.*
    prefix = "teleop" if "leader" in target else "robot"

    return [
        PYTHON, '-m', MODULE,
        f'--{prefix}.type={cfg["type"]}',
        f'--{prefix}.port={cfg["port"]}',
        f'--{prefix}.id={cfg["id"]}',
    ]


def main():
    parser = argparse.ArgumentParser(description="机械臂校准标定工具")
    parser.add_argument(
        "target",
        nargs="?",
        default=DEFAULT_TARGET,
        help=f"标定对象，可选: {', '.join(TARGETS.keys())}"
    )
    args = parser.parse_args()

    command = build_command(args.target)
    print(f"开始标定: {args.target}")
    print(f"  type = {TARGETS[args.target]['type']}")
    print(f"  port = {TARGETS[args.target]['port']}")
    print(f"  id   = {TARGETS[args.target]['id']}")
    run_command(command, new_window=True)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import time

from scripts.realman_realsense_utils import RealManReader
from scripts.Params import REALMAN_IP, REALMAN_LEVEL, REALMAN_PORT, REALMAN_THREAD_MODE


def main() -> None:
    parser = argparse.ArgumentParser(description='Print raw RealMan gripper state repeatedly.')
    parser.add_argument('--ip', default=REALMAN_IP)
    parser.add_argument('--robot-port', type=int, default=REALMAN_PORT)
    parser.add_argument('--level', type=int, default=REALMAN_LEVEL)
    parser.add_argument('--thread-mode', type=int, default=REALMAN_THREAD_MODE)
    parser.add_argument('--count', type=int, default=50)
    parser.add_argument('--interval', type=float, default=0.2)
    args = parser.parse_args()

    robot = RealManReader(args.ip, args.robot_port, args.level, args.thread_mode, verbose=True)
    try:
        for i in range(args.count):
            ret, state = robot.arm.rm_get_gripper_state()
            try:
                pos = robot.read_gripper_position()
            except Exception as exc:
                pos = f'ERROR: {exc}'
            print(f'{i:03d} ret={ret} parsed_pos={pos} raw={state}', flush=True)
            time.sleep(args.interval)
    finally:
        robot.close()


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse

from scripts.Params import REALMAN_IP, REALMAN_LEVEL, REALMAN_PORT, REALMAN_THREAD_MODE
from scripts.realman_realsense_utils import RealManReader, tcp_probe


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RealMan network/SDK connection check.")
    parser.add_argument("--ip", default=REALMAN_IP)
    parser.add_argument("--port", type=int, default=REALMAN_PORT)
    parser.add_argument("--level", type=int, default=REALMAN_LEVEL)
    parser.add_argument("--thread-mode", type=int, default=REALMAN_THREAD_MODE)
    parser.add_argument("--skip-sdk", action="store_true", help="Only probe TCP, do not create RM SDK handle.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("RealMan does not use the LeRobot MotorsBus USB-port finder.")
    print(f"Checking robot controller: {args.ip}:{args.port}")

    ok, message = tcp_probe(args.ip, args.port)
    print(message)
    if not ok:
        print("Check robot power/network first. Your PC and controller should be on the same subnet.")
        return

    if args.skip_sdk:
        return

    robot = None
    try:
        robot = RealManReader(
            args.ip,
            args.port,
            level=args.level,
            thread_mode=args.thread_mode,
            timeout_ms=1000,
            verbose=True,
        )
        state = robot.read_raw_state()
        print("RM SDK connection OK.")
        print(f"Current pose: {state.get('pose')}")
        print(f"Current joints(deg): {state.get('joint')}")
    finally:
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

from scripts.realman_realsense_utils import RealManReader


def pick_position(state: dict) -> float | None:
    for key in ("actpos", "position", "pos", "curr_pos", "current_position", "gripper_position"):
        if key in state:
            try:
                return float(state[key])
            except (TypeError, ValueError):
                pass
    for key, value in state.items():
        if isinstance(value, (int, float)) and any(token in key.lower() for token in ("pos", "open", "width")):
            return float(value)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Read gripper state through the RealMan controller SDK.")
    parser.add_argument("--ip", default="192.168.1.18")
    parser.add_argument("--robot-port", type=int, default=8080)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--thread-mode", type=int, default=2)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.2)
    args = parser.parse_args()

    robot = RealManReader(args.ip, args.robot_port, args.level, args.thread_mode, verbose=True)
    try:
        last = None
        changed = False
        for i in range(args.count):
            ret, state = robot.arm.rm_get_gripper_state()
            pos = pick_position(state) if ret == 0 else None
            if last is not None and pos is not None and abs(pos - last) > 1e-6:
                changed = True
            if pos is not None:
                last = pos
            print(f"{i:03d} ret={ret} pos={pos} state={state}", flush=True)
            time.sleep(args.interval)
        if changed:
            print("OK: RealMan gripper position changed.")
        else:
            print("WARN: no gripper position change observed during this run.")
    finally:
        robot.close()


if __name__ == "__main__":
    main()

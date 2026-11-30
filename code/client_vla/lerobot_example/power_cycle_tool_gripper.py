#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

from scripts.realman_realsense_utils import RealManReader


VOLTAGE_NAMES = {
    0: "0V/off",
    1: "5V",
    2: "12V",
    3: "24V",
}


def require_ok(ret: int, action: str) -> None:
    print(f"{action} ret={ret}", flush=True)
    if ret != 0:
        raise SystemExit(f"{action} failed with ret={ret}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Power-cycle the gripper through RealMan tool-end voltage output.")
    parser.add_argument("--ip", default="192.168.1.18")
    parser.add_argument("--robot-port", type=int, default=8080)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--thread-mode", type=int, default=2)
    parser.add_argument("--off-seconds", type=float, default=1.0)
    parser.add_argument("--on-voltage", type=int, default=3, choices=[1, 2, 3], help="1=5V, 2=12V, 3=24V")
    parser.add_argument("--close-modbus-port", type=int, default=1, help="Close this Modbus port before power cycling. Use -1 to skip.")
    parser.add_argument("--confirm", action="store_true")
    args = parser.parse_args()

    if not args.confirm:
        raise SystemExit("Safety stop: add --confirm to power-cycle the tool-end gripper supply.")
    if args.off_seconds < 0:
        raise SystemExit("--off-seconds must be non-negative")

    robot = RealManReader(args.ip, args.robot_port, args.level, args.thread_mode, verbose=True)
    try:
        ret, before = robot.arm.rm_get_tool_voltage()
        print(f"before tool voltage ret={ret}, voltage={before} ({VOLTAGE_NAMES.get(before, 'unknown')})", flush=True)

        if args.close_modbus_port >= 0:
            ret = robot.arm.rm_close_modbus_mode(args.close_modbus_port)
            print(f"close modbus port {args.close_modbus_port} ret={ret}", flush=True)

        require_ok(robot.arm.rm_set_tool_voltage(0), "set tool voltage 0V/off")
        print(f"waiting {args.off_seconds:.1f}s with tool power off...", flush=True)
        time.sleep(args.off_seconds)

        require_ok(robot.arm.rm_set_tool_voltage(args.on_voltage), f"set tool voltage {VOLTAGE_NAMES[args.on_voltage]}")
        time.sleep(0.5)

        ret, after = robot.arm.rm_get_tool_voltage()
        print(f"after tool voltage ret={ret}, voltage={after} ({VOLTAGE_NAMES.get(after, 'unknown')})", flush=True)
        print("Done. Re-run your Modbus gripper check script to reinitialize communication.", flush=True)
    finally:
        robot.close()


if __name__ == "__main__":
    main()

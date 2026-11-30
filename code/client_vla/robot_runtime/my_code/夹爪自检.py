#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable


SCRIPT_DIR = Path(__file__).resolve().parent
RM_API2_ROOT = os.environ.get("RM_API2_ROOT")
if RM_API2_ROOT:
    RM_API2_PYTHON = Path(RM_API2_ROOT).expanduser() / "Python"
    if RM_API2_PYTHON.is_dir():
        sys.path.insert(0, str(RM_API2_PYTHON))

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RM robot gripper self-check and restart tool.")
    parser.add_argument("--robot-ip", default="192.168.1.18")
    parser.add_argument("--robot-port", type=int, default=8080)
    parser.add_argument("--robot-level", type=int, default=3)
    parser.add_argument("--thread-mode", type=int, default=2)
    parser.add_argument("--backend", choices=["rm-sdk", "rm-plus"], default="rm-sdk")
    parser.add_argument("--restart", action=argparse.BooleanOptionalAction, default=True, help="Power-cycle tool port and reset RS485 mode before testing.")
    parser.add_argument("--tool-voltage", type=int, default=3, help="3 usually means 24V tool power on RealMan controller.")
    parser.add_argument("--power-off-voltage", type=int, default=0, help="Voltage value used for tool power off during restart.")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--speed", type=int, default=300)
    parser.add_argument("--force", type=int, default=220)
    parser.add_argument("--timeout", type=int, default=8000, help="SDK gripper command timeout, ms.")
    parser.add_argument("--cycles", type=int, default=2, help="Open-close-open test cycles.")
    parser.add_argument("--open-only", action="store_true")
    parser.add_argument("--close-only", action="store_true")
    parser.add_argument("--interactive", action="store_true", help="Ask before each gripper motion.")
    parser.add_argument("--settle", type=float, default=0.8)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--rm-plus-open", type=int, default=9000)
    parser.add_argument("--rm-plus-close", type=int, default=0)
    parser.add_argument("--rm-plus-position-addr", type=int, default=1025)
    return parser


class GripperSelfCheck:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.robot = RoboticArm(rm_thread_mode_e(args.thread_mode))
        self.handle = self.robot.rm_create_robot_arm(args.robot_ip, args.robot_port, args.robot_level)
        if self.handle.id == -1:
            raise RuntimeError(f"Failed to connect robot arm: {args.robot_ip}:{args.robot_port}")
        print(f"Connected RM robot: handle_id={self.handle.id}, ip={args.robot_ip}:{args.robot_port}")

    def disconnect(self) -> None:
        try:
            ret = self.robot.rm_delete_robot_arm()
            print(f"Disconnected robot: ret={ret}")
        except Exception as exc:
            print(f"Warning: disconnect failed: {exc}")

    def call(self, name: str, fn: Callable[[], Any], ok_ret: int = 0, retries: int | None = None, settle: float = 0.0) -> tuple[bool, Any]:
        attempts = self.args.retries + 1 if retries is None else retries + 1
        last_value = None
        for attempt in range(1, attempts + 1):
            try:
                value = fn()
                last_value = value
                ret = value[0] if isinstance(value, tuple) and value else value
                ok = ret == ok_ret
                print(f"[{name}] attempt {attempt}/{attempts}: ret={ret}, value={value}")
                if ok:
                    if settle > 0:
                        time.sleep(settle)
                    return True, value
            except Exception as exc:
                last_value = exc
                print(f"[{name}] attempt {attempt}/{attempts}: exception={exc}")
            time.sleep(0.4)
        return False, last_value

    def query_arm_state(self) -> None:
        self.call("get current arm state", lambda: self.robot.rm_get_current_arm_state(), retries=0)
        self.call("get joint degree", lambda: self.robot.rm_get_joint_degree(), retries=0)

    def query_tool_state(self) -> None:
        if hasattr(self.robot, "rm_get_tool_voltage"):
            self.call("get tool voltage", lambda: self.robot.rm_get_tool_voltage(), retries=0)
        if hasattr(self.robot, "rm_get_tool_rs485_mode_v4"):
            self.call("get tool rs485 mode v4", lambda: self.robot.rm_get_tool_rs485_mode_v4(), retries=0)
        elif hasattr(self.robot, "rm_get_tool_rs485_mode"):
            self.call("get tool rs485 mode", lambda: self.robot.rm_get_tool_rs485_mode(), retries=0)
        self.query_gripper_state()

    def query_gripper_state(self) -> None:
        if self.args.backend == "rm-plus":
            for name in ("rm_get_rm_plus_mode", "rm_get_rm_plus_base_info", "rm_get_rm_plus_state_info"):
                if hasattr(self.robot, name):
                    self.call(name, lambda n=name: getattr(self.robot, n)(), retries=0)
                else:
                    print(f"[{name}] unavailable in this SDK")
            return
        if hasattr(self.robot, "rm_get_gripper_state"):
            self.call("get gripper state", lambda: self.robot.rm_get_gripper_state(), retries=0)
        else:
            print("[get gripper state] unavailable in this SDK")

    def restart_tool_port(self) -> bool:
        print("\n=== Restart tool power / RS485 ===")
        ok_all = True
        if hasattr(self.robot, "rm_set_tool_voltage"):
            off_ok, _ = self.call("tool power off", lambda: self.robot.rm_set_tool_voltage(self.args.power_off_voltage), settle=1.2)
            on_ok, _ = self.call("tool power on", lambda: self.robot.rm_set_tool_voltage(self.args.tool_voltage), settle=1.5)
            ok_all = ok_all and off_ok and on_ok
        else:
            print("[tool voltage] unavailable in this SDK")
            ok_all = False

        if self.args.backend == "rm-plus":
            if hasattr(self.robot, "rm_set_rm_plus_mode"):
                ok, _ = self.call("set rm-plus mode", lambda: self.robot.rm_set_rm_plus_mode(self.args.baudrate), settle=0.5)
                ok_all = ok_all and ok
            else:
                print("[set rm-plus mode] unavailable; try --backend rm-sdk")
                ok_all = False
        else:
            if hasattr(self.robot, "rm_set_tool_rs485_mode"):
                ok, _ = self.call("set tool RS485 gripper mode", lambda: self.robot.rm_set_tool_rs485_mode(2, self.args.baudrate), settle=0.5)
                ok_all = ok_all and ok
            else:
                print("[set tool RS485 gripper mode] unavailable in this SDK")
                ok_all = False
        self.query_tool_state()
        return ok_all

    def confirm(self, action: str) -> bool:
        if not self.args.interactive:
            return True
        raw = input(f"About to {action}. Press Enter to continue, q to skip: ").strip().lower()
        return raw not in {"q", "quit", "n", "no"}

    def open_gripper(self) -> bool:
        if not self.confirm("OPEN gripper"):
            print("Skipped open.")
            return False
        if self.args.backend == "rm-plus":
            return self.set_rm_plus_position(self.args.rm_plus_open, "rm-plus open")
        ok, _ = self.call(
            "open gripper",
            lambda: self.robot.rm_set_gripper_release(self.args.speed, True, self.args.timeout),
            settle=self.args.settle,
        )
        self.query_gripper_state()
        return ok

    def close_gripper(self) -> bool:
        if not self.confirm("CLOSE gripper"):
            print("Skipped close.")
            return False
        if self.args.backend == "rm-plus":
            return self.set_rm_plus_position(self.args.rm_plus_close, "rm-plus close")
        if hasattr(self.robot, "rm_set_gripper_pick_on"):
            fn = lambda: self.robot.rm_set_gripper_pick_on(self.args.speed, self.args.force, True, self.args.timeout)
            name = "close gripper pick_on"
        else:
            fn = lambda: self.robot.rm_set_gripper_pick(self.args.speed, self.args.force, True, self.args.timeout)
            name = "close gripper pick"
        ok, _ = self.call(name, fn, settle=self.args.settle)
        self.query_gripper_state()
        return ok

    def set_rm_plus_position(self, position: int, name: str) -> bool:
        if hasattr(self.robot, "rm_write_single_register"):
            ok, _ = self.call(name, lambda: self.robot.rm_write_single_register(1, self.args.rm_plus_position_addr, int(position)), settle=self.args.settle)
        elif hasattr(self.robot, "rm_write_register"):
            ok, _ = self.call(name, lambda: self.robot.rm_write_register(1, self.args.rm_plus_position_addr, int(position)), settle=self.args.settle)
        else:
            print(f"[{name}] no register write API found; use --backend rm-sdk or keyboard_arm_gripper_control.py")
            ok = False
        self.query_gripper_state()
        return ok

    def run(self) -> bool:
        print("=== Initial state ===")
        self.query_arm_state()
        self.query_tool_state()

        restart_ok = True
        if self.args.restart:
            restart_ok = self.restart_tool_port()

        print("\n=== Gripper motion self-check ===")
        results: list[tuple[str, bool]] = []
        if self.args.open_only:
            results.append(("open", self.open_gripper()))
        elif self.args.close_only:
            results.append(("close", self.close_gripper()))
        else:
            for cycle in range(1, max(1, self.args.cycles) + 1):
                print(f"\n--- cycle {cycle}/{self.args.cycles} ---")
                results.append((f"cycle{cycle}_open1", self.open_gripper()))
                results.append((f"cycle{cycle}_close", self.close_gripper()))
                results.append((f"cycle{cycle}_open2", self.open_gripper()))

        motion_ok = all(ok for _, ok in results) if results else False
        print("\n=== Summary ===")
        print(f"restart_ok={restart_ok}")
        for name, ok in results:
            print(f"{name}: {'OK' if ok else 'FAIL'}")
        print(f"overall={'OK' if restart_ok and motion_ok else 'FAIL'}")
        if not restart_ok or not motion_ok:
            print("Troubleshooting hints:")
            print("1. Check gripper 24V/tool cable and RS485 A/B wiring.")
            print("2. Try --baudrate 115200 or the baudrate configured on the gripper.")
            print("3. If this is RM-PLUS gripper, try --backend rm-plus.")
            print("4. If commands return 0 but no motion, check mechanical jam or gripper power.")
        return restart_ok and motion_ok


def main() -> None:
    args = build_parser().parse_args()
    checker = GripperSelfCheck(args)
    ok = False
    try:
        ok = checker.run()
    finally:
        time.sleep(0.2)
        checker.disconnect()
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()

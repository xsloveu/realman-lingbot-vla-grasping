#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time

from scripts.realman_realsense_utils import RealManReader
from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t


def signed32(hi: int, lo: int) -> int:
    value = ((int(hi) & 0xFFFF) << 16) | (int(lo) & 0xFFFF)
    if value & 0x80000000:
        value -= 0x100000000
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Read Changingtek position registers through RealMan tool/controller Modbus.")
    parser.add_argument("--ip", default="192.168.1.18")
    parser.add_argument("--robot-port", type=int, default=8080)
    parser.add_argument("--level", type=int, default=3)
    parser.add_argument("--thread-mode", type=int, default=2)
    parser.add_argument("--rm-port", type=int, default=1, help="0=controller RS485, 1=tool-end RS485")
    parser.add_argument("--baudrate", type=int, default=115200)
    parser.add_argument("--timeout-100ms", type=int, default=5)
    parser.add_argument("--slave-id", type=int, default=1)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.2)
    args = parser.parse_args()

    robot = RealManReader(args.ip, args.robot_port, args.level, args.thread_mode, verbose=True)
    try:
        ret = robot.arm.rm_set_modbus_mode(args.rm_port, args.baudrate, args.timeout_100ms)
        print(f"rm_set_modbus_mode(port={args.rm_port}, baudrate={args.baudrate}) ret={ret}", flush=True)
        if ret != 0:
            raise SystemExit("Failed to enable RealMan Modbus mode. Try --rm-port 0 or check controller/tool RS485 mode.")

        last = None
        changed = False
        for i in range(args.count):
            p_hi = rm_peripheral_read_write_params_t(args.rm_port, 0x0418, args.slave_id, 1)
            p_lo = rm_peripheral_read_write_params_t(args.rm_port, 0x0419, args.slave_id, 1)
            ret_hi, hi = robot.arm.rm_read_holding_registers(p_hi)
            ret_lo, lo = robot.arm.rm_read_holding_registers(p_lo)
            pos = signed32(hi, lo) if ret_hi == 0 and ret_lo == 0 else None
            if last is not None and pos is not None and pos != last:
                changed = True
            if pos is not None:
                last = pos
            print(f"{i:03d} ret_hi={ret_hi} hi={hi} ret_lo={ret_lo} lo={lo} position={pos}", flush=True)
            time.sleep(args.interval)
        if changed:
            print("OK: Changingtek Modbus position changed through RealMan.")
        else:
            print("WARN: no Changingtek Modbus position change observed during this run.")
    finally:
        try:
            robot.arm.rm_close_modbus_mode(args.rm_port)
        except Exception:
            pass
        robot.close()


if __name__ == "__main__":
    main()

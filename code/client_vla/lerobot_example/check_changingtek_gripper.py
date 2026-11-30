from __future__ import annotations

import argparse
import time
from pathlib import Path

from scripts.Params import (
    CHANGINGTEK_GRIPPER_BAUDRATE,
    CHANGINGTEK_GRIPPER_PORT,
    CHANGINGTEK_GRIPPER_SLAVE_ID,
    CHANGINGTEK_GRIPPER_TIMEOUT,
)
from scripts.realman_realsense_utils import ChangingtekGripperReader


def candidate_ports() -> list[str]:
    ports = [str(p) for p in sorted(Path("/dev").glob("ttyUSB*"))]
    ports += [str(p) for p in sorted(Path("/dev").glob("ttyACM*"))]
    ports += [f"/dev/ttyS{i}" for i in range(0, 16)]
    return list(dict.fromkeys(ports))


def find_port(slave_id: int, baudrate: int, timeout: float) -> str:
    for port in candidate_ports():
        try:
            gripper = ChangingtekGripperReader(port, slave_id, baudrate, timeout)
            try:
                pos = gripper.read_position()
                print(f"[OK] {port}: position={pos}")
                return port
            finally:
                gripper.close()
        except Exception as exc:
            print(f"[SKIP] {port}: {type(exc).__name__}: {exc}")
    raise SystemExit("No responding Changingtek gripper port found.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Print Changingtek gripper real position.")
    parser.add_argument("--port", default=CHANGINGTEK_GRIPPER_PORT, help="Use 'auto' to scan /dev/ttyUSB*, /dev/ttyACM*, and /dev/ttyS*.")
    parser.add_argument("--slave-id", type=int, default=CHANGINGTEK_GRIPPER_SLAVE_ID)
    parser.add_argument("--baudrate", type=int, default=CHANGINGTEK_GRIPPER_BAUDRATE)
    parser.add_argument("--timeout", type=float, default=CHANGINGTEK_GRIPPER_TIMEOUT)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--interval", type=float, default=0.2)
    args = parser.parse_args()

    port = find_port(args.slave_id, args.baudrate, args.timeout) if args.port == "auto" else args.port
    print(f"[INFO] Reading Changingtek gripper from {port}")
    gripper = ChangingtekGripperReader(port, args.slave_id, args.baudrate, args.timeout)
    try:
        for i in range(args.count):
            print(f"{i:03d} position={gripper.read_position()}", flush=True)
            time.sleep(args.interval)
    finally:
        gripper.close()


if __name__ == "__main__":
    main()

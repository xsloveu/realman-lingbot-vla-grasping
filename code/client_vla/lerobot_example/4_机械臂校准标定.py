#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from scripts.Params import (
    REALMAN_IP,
    REALMAN_LEVEL,
    REALMAN_PORT,
    REALMAN_STATE_SOURCE,
    REALMAN_THREAD_MODE,
)
from scripts.realman_realsense_utils import RealManReader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "RealMan single-arm calibration check. This does not run LeRobot servo calibration; "
            "it records the current RealMan state as the collection reference."
        )
    )
    parser.add_argument("--ip", default=REALMAN_IP)
    parser.add_argument("--port", type=int, default=REALMAN_PORT)
    parser.add_argument("--level", type=int, default=REALMAN_LEVEL)
    parser.add_argument("--thread-mode", type=int, default=REALMAN_THREAD_MODE)
    parser.add_argument("--state-source", choices=["joint_deg", "joint_rad", "pose"], default=REALMAN_STATE_SOURCE)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--interval", type=float, default=0.1)
    parser.add_argument("--output", default="outputs/realman_reference_state.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    robot = None
    try:
        robot = RealManReader(args.ip, args.port, args.level, args.thread_mode, verbose=True)
        print("Reading RealMan state samples. Keep the arm still.")
        states = []
        raw_state = None
        for idx in range(args.samples):
            raw_state = robot.read_raw_state()
            state = robot.read_vector(args.state_source)
            states.append(state)
            print(f"\r  sample {idx + 1}/{args.samples}: dim={state.size}", end="", flush=True)
            time.sleep(args.interval)
        print()

        stacked = np.stack(states)
        mean = stacked.mean(axis=0)
        std = stacked.std(axis=0)
        payload = {
            "robot": "realman",
            "ip": args.ip,
            "port": args.port,
            "state_source": args.state_source,
            "state_dim": int(mean.size),
            "reference_state": mean.astype(float).tolist(),
            "sample_std": std.astype(float).tolist(),
            "last_raw_pose": raw_state.get("pose") if isinstance(raw_state, dict) else None,
            "last_raw_joint": raw_state.get("joint") if isinstance(raw_state, dict) else None,
        }
        output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        print("RealMan state check OK.")
        print(f"Reference state saved to: {output.resolve()}")
        print(f"reference_state: {[round(float(v), 5) for v in mean.tolist()]}")
        print(f"sample_std max: {float(std.max()):.6f}")
        if float(std.max()) > 0.05:
            print("[WARN] The arm moved during sampling. Re-run this script with the arm still.")
    finally:
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    main()

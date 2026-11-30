from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e


ROBOT_IP = "192.168.1.18"
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2


def get_current_tcp_pose(arm: RoboticArm) -> tuple[int, list[float] | None, dict | None]:
    ret, state = arm.rm_get_current_arm_state()
    if ret != 0:
        return ret, None, state if isinstance(state, dict) else None

    pose = state.get("pose") if isinstance(state, dict) else None
    if pose is None or len(pose) < 6:
        return -3, None, state if isinstance(state, dict) else None

    return 0, [float(value) for value in pose[:6]], state


def format_pose(pose: list[float]) -> str:
    x, y, z, rx, ry, rz = pose
    return (
        f"x={x:.5f}, y={y:.5f}, z={z:.5f}, "
        f"rx={rx:.5f}, ry={ry:.5f}, rz={rz:.5f}"
    )


def build_ranges(samples: list[dict], margin_m: float) -> dict[str, tuple[float, float]]:
    xs = [item["pose"][0] for item in samples]
    ys = [item["pose"][1] for item in samples]
    zs = [item["pose"][2] for item in samples]

    def shrink(values: list[float]) -> tuple[float, float]:
        low = min(values) + margin_m
        high = max(values) - margin_m
        if low > high:
            center = (min(values) + max(values)) / 2.0
            low = high = center
        return round(low, 5), round(high, 5)

    return {
        "x": shrink(xs),
        "y": shrink(ys),
        "z": shrink(zs),
    }


def save_samples(samples: list[dict], ranges: dict[str, tuple[float, float]], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = output_dir / f"robot_safe_range_samples_{timestamp}.csv"
    json_path = output_dir / f"robot_safe_range_samples_{timestamp}.json"

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["index", "label", "x", "y", "z", "rx", "ry", "rz"])
        for index, item in enumerate(samples, start=1):
            writer.writerow([index, item["label"], *item["pose"]])

    with json_path.open("w", encoding="utf-8") as file:
        json.dump({"samples": samples, "suggested_ranges": ranges}, file, indent=2)

    return csv_path, json_path


def print_summary(samples: list[dict], margin_m: float) -> dict[str, tuple[float, float]]:
    ranges = build_ranges(samples, margin_m)
    print("\nMeasured samples:")
    for index, item in enumerate(samples, start=1):
        print(f"  {index:02d}. {item['label']}: {format_pose(item['pose'])}")

    print("\nSuggested safe range for yolo_realsense_robot_move.py:")
    print(f"SAFE_X_RANGE = {ranges['x']}")
    print(f"SAFE_Y_RANGE = {ranges['y']}")
    print(f"SAFE_Z_RANGE = {ranges['z']}")
    print(f"\nMargin applied inward: {margin_m:.3f} m")
    return ranges


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure robot TCP workspace limits for SAFE_*_RANGE.")
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--port", type=int, default=ROBOT_PORT)
    parser.add_argument("--level", type=int, default=ROBOT_LEVEL)
    parser.add_argument("--margin", type=float, default=0.03, help="Inward safety margin in meters.")
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parent / "calib_outputs"),
        help="Directory for csv/json sample logs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arm = RoboticArm(rm_thread_mode_e(ROBOT_THREAD_MODE))
    handle = arm.rm_create_robot_arm(args.ip, args.port, args.level)
    if handle.id == -1:
        raise RuntimeError(f"Failed to connect robot arm: {args.ip}:{args.port}")

    samples: list[dict] = []
    print(f"Connected to robot arm, handle id: {handle.id}")
    print("This script only reads current TCP pose. It does not command robot motion.")
    print("Move the TCP to each workspace boundary point, then use commands below.")
    print("Commands: p=print current pose, s=save current pose, u=undo last, q=finish")
    print("Suggested boundary labels: left_front, right_front, left_back, right_back, low, high")

    try:
        while True:
            command = input("\ncommand [p/s/u/q]: ").strip().lower()
            if command == "q":
                break
            if command == "u":
                if samples:
                    removed = samples.pop()
                    print(f"Removed sample: {removed['label']} {format_pose(removed['pose'])}")
                else:
                    print("No sample to remove.")
                continue
            if command not in {"p", "s"}:
                print("Unknown command. Use p, s, u, or q.")
                continue

            ret, pose, state = get_current_tcp_pose(arm)
            if ret != 0 or pose is None:
                print(f"Failed to read current arm state, ret={ret}, state={state}")
                continue

            print(f"Current TCP pose: {format_pose(pose)}")
            if command == "s":
                label = input("label for this point: ").strip() or f"sample_{len(samples) + 1}"
                samples.append({"label": label, "pose": pose, "saved_at": time.time()})
                print(f"Saved sample #{len(samples)}: {label}")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    finally:
        time.sleep(0.2)
        arm.rm_delete_robot_arm()
        print("Disconnected from robot arm")

    if len(samples) < 2:
        print("Need at least 2 samples to calculate ranges.")
        return

    ranges = print_summary(samples, args.margin)
    csv_path, json_path = save_samples(samples, ranges, Path(args.output_dir))
    print(f"\nSaved CSV: {csv_path}")
    print(f"Saved JSON: {json_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
from __future__ import annotations

from collections import defaultdict

from scripts.realman_realsense_utils import list_realsense_devices


def main() -> None:
    try:
        devices = list_realsense_devices()
    except ImportError as exc:
        raise SystemExit("Missing pyrealsense2. Install it in the ros2_vla env before testing RealSense.") from exc
    except RuntimeError as exc:
        raise SystemExit(
            f"pyrealsense2 failed to initialize: {exc}\n"
            "If lsusb can see the D435i, this is usually USB passthrough, udev, or permission related."
        ) from exc

    if not devices:
        print("No RealSense devices were detected by pyrealsense2.")
        print("If lsusb can see the D435i but this script cannot, check USB passthrough/permissions/librealsense.")
        return

    print("--- Detected RealSense Devices ---")
    for idx, device in enumerate(devices):
        info = device["info"]
        print(f"Device #{idx}")
        print(f"  name: {info.get('name')}")
        print(f"  serial_number: {info.get('serial_number')}")
        print(f"  firmware_version: {info.get('firmware_version')}")
        print(f"  usb_type_descriptor: {info.get('usb_type_descriptor')}")

        compact = defaultdict(set)
        for sensor in device["sensors"]:
            print(f"  sensor: {sensor['name']}")
            for profile in sensor["profiles"]:
                stream = profile.get("stream")
                fmt = profile.get("format")
                width = profile.get("width")
                height = profile.get("height")
                fps = profile.get("fps")
                if width and height:
                    compact[(stream, fmt)].add(f"{width}x{height}@{fps}")
        print("  common video profiles:")
        for (stream, fmt), values in sorted(compact.items()):
            preview = ", ".join(sorted(values)[:8])
            suffix = " ..." if len(values) > 8 else ""
            print(f"    {stream}/{fmt}: {preview}{suffix}")
    print("--------------------")


if __name__ == "__main__":
    main()

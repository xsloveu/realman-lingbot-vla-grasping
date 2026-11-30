from __future__ import annotations

import os
import socket
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def find_robot_vision_root(start: Path | None = None) -> Path | None:
    configured = os.environ.get("ROBOT_VISION_ROOT")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if candidate.is_dir():
            return candidate
    start = Path(__file__).resolve() if start is None else start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "Robotic_Arm").exists():
            return candidate
        if (candidate / "code" / "robot_vision" / "Robotic_Arm").exists():
            return candidate / "code" / "robot_vision"
    return None


def find_lerobot_root(start: Path | None = None) -> Path:
    configured = os.environ.get("LEROBOT_ROOT")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if (candidate / "src" / "lerobot").is_dir():
            return candidate
    start = Path(__file__).resolve() if start is None else start.resolve()
    for candidate in (start, *start.parents):
        if (candidate / "src" / "lerobot").exists():
            return candidate
    fallback = Path(__file__).resolve().parents[3] / "lerobot"
    if (fallback / "src" / "lerobot").exists():
        return fallback
    raise RuntimeError("Could not locate lerobot root")


def setup_import_paths(include_lerobot: bool = False) -> None:
    robot_vision_root = find_robot_vision_root()
    paths = [robot_vision_root] if robot_vision_root is not None else []
    if include_lerobot:
        paths.append(find_lerobot_root() / "src")
    for path in paths:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def tcp_probe(ip: str, port: int, timeout_s: float = 2.0) -> tuple[bool, str]:
    try:
        with socket.create_connection((ip, port), timeout=timeout_s):
            return True, f"TCP {ip}:{port} is reachable"
    except OSError as exc:
        return False, f"TCP {ip}:{port} is not reachable: {exc}"


class RealManReader:
    def __init__(
        self,
        ip: str,
        port: int,
        level: int = 3,
        thread_mode: int = 2,
        timeout_ms: int = 1000,
        verbose: bool = False,
    ):
        setup_import_paths()
        from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

        self.verbose = verbose
        self.arm = RoboticArm(rm_thread_mode_e(thread_mode))
        try:
            self.arm.rm_set_timeout(timeout_ms)
        except Exception as exc:
            if verbose:
                print(f"[WARN] RM SDK timeout setup skipped: {exc}")
        self.handle = self.arm.rm_create_robot_arm(ip, port, level)
        if not self.handle or self.handle.id == -1:
            raise RuntimeError(f"Failed to connect RealMan robot: {ip}:{port}")
        if verbose:
            print(f"[INFO] Connected RealMan robot, handle id={self.handle.id}")

    def read_raw_state(self) -> dict[str, Any]:
        ret, state = self.arm.rm_get_current_arm_state()
        if ret != 0:
            raise RuntimeError(f"rm_get_current_arm_state failed, ret={ret}, state={state}")
        return state

    def read_pose(self) -> list[float]:
        state = self.read_raw_state()
        pose = state.get("pose", [])
        if not isinstance(pose, list) or len(pose) < 6:
            raise RuntimeError(f"Invalid pose in RealMan state: {state}")
        return [float(v) for v in pose[:6]]

    def read_joints(self) -> list[float]:
        state = self.read_raw_state()
        joints = state.get("joint", [])
        if isinstance(joints, list) and joints:
            return [float(v) for v in joints]
        ret, joints = self.arm.rm_get_joint_degree()
        if ret != 0:
            raise RuntimeError(f"rm_get_joint_degree failed, ret={ret}, joints={joints}")
        return [float(v) for v in joints]

    def read_gripper_position(self) -> float:
        ret, gripper_state = self.arm.rm_get_gripper_state()
        if ret != 0:
            raise RuntimeError(f"rm_get_gripper_state failed, ret={ret}, state={gripper_state}")
        for key in ("actpos", "position", "pos"):
            if key in gripper_state:
                return float(gripper_state[key])
        raise RuntimeError(f"No gripper position field in state: {gripper_state}")

    def read_arm_vector(self, source: str = "joint_deg") -> np.ndarray:
        if source == "pose":
            values = self.read_pose()
        elif source == "joint_deg":
            values = self.read_joints()
        elif source == "joint_rad":
            values = np.deg2rad(np.asarray(self.read_joints(), dtype=np.float32)).tolist()
        else:
            raise ValueError(f"Unsupported state source: {source}")
        return np.asarray(values, dtype=np.float32)

    def read_vector(self, source: str = "joint_deg", gripper_reader: Any | None = None) -> np.ndarray:
        arm = self.read_arm_vector(source)
        if gripper_reader is None:
            gripper_pos = self.read_gripper_position()
        else:
            gripper_pos = gripper_reader.read_position()
        gripper = np.asarray([gripper_pos], dtype=np.float32)
        return np.concatenate([arm, gripper]).astype(np.float32)

    def close(self) -> None:
        time.sleep(0.1)
        self.arm.rm_delete_robot_arm()


class RealSenseCamera:
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        serial: str | None = None,
        enable_depth: bool = False,
    ):
        import pyrealsense2 as rs

        self.rs = rs
        self.width = width
        self.height = height
        self.fps = fps
        self.serial = serial
        self.enable_depth = enable_depth
        self.pipeline = None
        self.config = None
        self.profile = None
        self.start()

    def start(self) -> None:
        self.pipeline = self.rs.pipeline()
        self.config = self.rs.config()
        if self.serial:
            self.config.enable_device(self.serial)
        self.config.enable_stream(self.rs.stream.color, self.width, self.height, self.rs.format.bgr8, self.fps)
        if self.enable_depth:
            self.config.enable_stream(self.rs.stream.depth, self.width, self.height, self.rs.format.z16, self.fps)
        self.profile = self.pipeline.start(self.config)

    def restart(self, warmup_frames: int = 5, timeout_ms: int = 10000) -> None:
        self.close()
        time.sleep(0.5)
        self.start()
        last_error = None
        for _ in range(max(0, warmup_frames)):
            try:
                self.read(timeout_ms=timeout_ms)
            except Exception as exc:
                last_error = exc
                time.sleep(0.1)
        if last_error is not None:
            # Keep the restarted pipeline alive; the caller will perform the real retry.
            pass

    def read(self, timeout_ms: int = 5000) -> tuple[np.ndarray, np.ndarray | None]:
        if self.pipeline is None:
            self.start()
        frames = self.pipeline.wait_for_frames(timeout_ms)
        color_frame = frames.get_color_frame()
        if not color_frame:
            raise RuntimeError("RealSense color frame is not available")
        color_bgr = np.asanyarray(color_frame.get_data())
        depth = None
        if self.enable_depth:
            depth_frame = frames.get_depth_frame()
            if depth_frame:
                depth = np.asanyarray(depth_frame.get_data())
        return color_bgr, depth

    def read_rgb(self, timeout_ms: int = 5000) -> np.ndarray:
        import cv2

        color_bgr, _ = self.read(timeout_ms=timeout_ms)
        return cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

    def read_rgb_resilient(
        self,
        timeout_ms: int = 10000,
        retries: int = 3,
        restart_retries: int = 2,
        warmup_frames: int = 5,
    ) -> np.ndarray:
        self.last_read_restarted = False
        last_error = None
        for attempt in range(max(1, retries)):
            try:
                return self.read_rgb(timeout_ms=timeout_ms)
            except Exception as exc:
                last_error = exc
                print(f"\n[WARN] RealSense frame read failed, retry {attempt + 1}/{max(1, retries)}: {exc}", flush=True)
                time.sleep(0.1)
        for restart_idx in range(max(0, restart_retries)):
            print(f"\n[WARN] Restarting RealSense pipeline {restart_idx + 1}/{max(0, restart_retries)}", flush=True)
            self.last_read_restarted = True
            self.restart(warmup_frames=warmup_frames, timeout_ms=timeout_ms)
            for attempt in range(max(1, retries)):
                try:
                    return self.read_rgb(timeout_ms=timeout_ms)
                except Exception as exc:
                    last_error = exc
                    print(
                        f"\n[WARN] RealSense frame read failed after restart, "
                        f"retry {attempt + 1}/{max(1, retries)}: {exc}",
                        flush=True,
                    )
                    time.sleep(0.1)
        raise RuntimeError(f"RealSense frame read failed after retries/restarts: {last_error}")

    def close(self) -> None:
        if self.pipeline is not None:
            try:
                self.pipeline.stop()
            except Exception:
                pass
            self.pipeline = None


def open_realsense_with_fallback(
    width: int = 640,
    height: int = 480,
    fps: int = 30,
    serial: str | None = None,
    enable_depth: bool = False,
    timeout_ms: int = 5000,
) -> tuple[RealSenseCamera, tuple[int, int, int]]:
    candidates = [
        (width, height, fps),
        (width, height, 15),
        (640, 480, 30),
        (640, 480, 15),
        (424, 240, 30),
        (424, 240, 15),
        (320, 240, 30),
        (320, 240, 15),
    ]
    tried = set()
    errors = []
    for cand_width, cand_height, cand_fps in candidates:
        candidate = (cand_width, cand_height, cand_fps)
        if candidate in tried:
            continue
        tried.add(candidate)
        camera = None
        try:
            print(
                f"[INFO] Trying RealSense color stream: "
                f"{cand_width}x{cand_height}@{cand_fps}, depth={enable_depth}"
            )
            camera = RealSenseCamera(
                width=cand_width,
                height=cand_height,
                fps=cand_fps,
                serial=serial,
                enable_depth=enable_depth,
            )
            for _ in range(3):
                camera.read(timeout_ms=timeout_ms)
            print(f"[INFO] RealSense stream OK: {cand_width}x{cand_height}@{cand_fps}")
            return camera, candidate
        except Exception as exc:
            errors.append(f"{cand_width}x{cand_height}@{cand_fps}: {exc}")
            if camera is not None:
                try:
                    camera.close()
                except Exception:
                    pass
    raise RuntimeError("Could not receive RealSense frames. Tried:\n  " + "\n  ".join(errors))


def list_realsense_devices() -> list[dict[str, Any]]:
    import pyrealsense2 as rs

    ctx = rs.context()
    devices = []
    for dev in ctx.query_devices():
        info = {}
        for item in (
            rs.camera_info.name,
            rs.camera_info.serial_number,
            rs.camera_info.firmware_version,
            rs.camera_info.usb_type_descriptor,
        ):
            if dev.supports(item):
                info[str(item).split(".")[-1]] = dev.get_info(item)
        sensors = []
        for sensor in dev.query_sensors():
            profiles = []
            for profile in sensor.get_stream_profiles():
                try:
                    video = profile.as_video_stream_profile()
                    profiles.append(
                        {
                            "stream": str(profile.stream_type()).split(".")[-1],
                            "format": str(profile.format()).split(".")[-1],
                            "width": video.width(),
                            "height": video.height(),
                            "fps": profile.fps(),
                        }
                    )
                except RuntimeError:
                    profiles.append(
                        {
                            "stream": str(profile.stream_type()).split(".")[-1],
                            "format": str(profile.format()).split(".")[-1],
                            "fps": profile.fps(),
                        }
                    )
            sensors.append({"name": sensor.get_info(rs.camera_info.name), "profiles": profiles})
        devices.append({"info": info, "sensors": sensors})
    return devices


def summarize_array(array: np.ndarray) -> str:
    return (
        f"shape={tuple(array.shape)}, dtype={array.dtype}, "
        f"min={float(array.min()):.3f}, max={float(array.max()):.3f}"
    )


def _modbus_crc16(data: bytes) -> bytes:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return bytes((crc & 0xFF, (crc >> 8) & 0xFF))


class GripperCommandFileReader:
    """Read the latest commanded gripper target written by the keyboard control script."""

    def __init__(self, path: str = "/tmp/realman_gripper_target.txt", default: float = 0.0):
        self.path = Path(path)
        self.last_value = float(default)

    def read_position(self) -> float:
        try:
            text = self.path.read_text().strip().split()[0]
            self.last_value = float(text)
        except Exception:
            pass
        return self.last_value

    def close(self) -> None:
        pass


class RealManToolModbusGripperReader:
    """Read a Changingtek gripper connected to the RealMan controller/tool RS485 port."""

    def __init__(self, arm: Any, rm_port: int = 1, slave_id: int = 1, baudrate: int = 115200, timeout_100ms: int = 5):
        from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

        self.arm = arm
        self.rm_port = rm_port
        self.slave_id = slave_id
        self._params_cls = rm_peripheral_read_write_params_t
        self._modbus_enabled = False
        ret = self.arm.rm_set_modbus_mode(rm_port, baudrate, timeout_100ms)
        if ret != 0:
            raise RuntimeError(
                f"rm_set_modbus_mode failed, ret={ret}, rm_port={rm_port}, baudrate={baudrate}"
            )
        self._modbus_enabled = True

    @staticmethod
    def _signed32(hi: int, lo: int) -> int:
        value = ((int(hi) & 0xFFFF) << 16) | (int(lo) & 0xFFFF)
        if value & 0x80000000:
            value -= 0x100000000
        return value

    def _read_register(self, address: int) -> int:
        params = self._params_cls(self.rm_port, address, self.slave_id, 1)
        ret, value = self.arm.rm_read_holding_registers(params)
        if ret != 0:
            raise RuntimeError(
                f"rm_read_holding_registers failed, ret={ret}, rm_port={self.rm_port}, "
                f"slave_id={self.slave_id}, address=0x{address:04X}"
            )
        return int(value)

    def read_position(self) -> float:
        hi = self._read_register(0x0418)
        lo = self._read_register(0x0419)
        return float(self._signed32(hi, lo))

    def close(self) -> None:
        if self._modbus_enabled:
            try:
                self.arm.rm_close_modbus_mode(self.rm_port)
            except Exception:
                pass
            self._modbus_enabled = False


class _TcpChangingtekController:
    def __init__(self, endpoint: str, slave_id: int = 1, timeout: float = 0.5):
        import socket
        from urllib.parse import urlparse

        parsed = urlparse(endpoint)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 15020
        self.slave_id = slave_id
        self.timeout = timeout
        self.socket = socket

    def _request(self, payload: bytes, expected_len: int) -> bytes:
        frame = payload + _modbus_crc16(payload)
        with self.socket.create_connection((self.host, self.port), timeout=self.timeout) as sock:
            sock.settimeout(self.timeout)
            sock.sendall(frame)
            data = bytearray()
            while len(data) < expected_len:
                chunk = sock.recv(expected_len - len(data))
                if not chunk:
                    break
                data.extend(chunk)
        if len(data) < expected_len:
            raise RuntimeError(f"Short Modbus response from TCP bridge: got {len(data)}, expected {expected_len}")
        body, crc = bytes(data[:-2]), bytes(data[-2:])
        if _modbus_crc16(body) != crc:
            raise RuntimeError(f"Bad Modbus CRC from TCP bridge: {bytes(data).hex()}")
        return bytes(data)

    def read_real_position(self) -> int:
        payload = bytes((self.slave_id, 0x03, 0x04, 0x18, 0x00, 0x02))
        response = self._request(payload, expected_len=9)
        if response[0] != self.slave_id or response[1] != 0x03 or response[2] != 4:
            raise RuntimeError(f"Unexpected Modbus response: {response.hex()}")
        combined = (response[3] << 24) | (response[4] << 16) | (response[5] << 8) | response[6]
        if combined & 0x80000000:
            combined -= 0x100000000
        return combined


class ChangingtekGripperReader:
    def __init__(self, port: str, slave_id: int = 1, baudrate: int = 115200, timeout: float = 0.2):
        if port.startswith("tcp://"):
            self.controller = _TcpChangingtekController(port, slave_id=slave_id, timeout=max(timeout, 0.5))
            return

        import importlib.util

        sdk_path = Path(
            os.environ.get(
                "CHANGINGTEK_SDK",
                str(Path(__file__).resolve().parents[2] / "vendor" / "changingtek_p_rtu_Servo.py"),
            )
        ).expanduser()
        if not sdk_path.exists():
            raise RuntimeError(f"Changingtek SDK not found: {sdk_path}")
        spec = importlib.util.spec_from_file_location("changingtek_p_rtu_Servo", sdk_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load Changingtek SDK: {sdk_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.controller = module.MotorController(port, slave_id=slave_id, baudrate=baudrate, timeout=timeout)

    def read_position(self) -> float:
        return float(self.controller.read_real_position())

    def close(self) -> None:
        stop = getattr(self.controller, "stop_monitoring", None)
        if callable(stop):
            try:
                stop()
            except Exception:
                pass

from __future__ import annotations

import argparse
import functools
import os
import sys
import time
from pathlib import Path

import numpy as np


CODE_ROOT = Path(__file__).resolve().parents[3]
CLIENT_ROOT = CODE_ROOT / "client_vla"
ROBOT_VISION_ROOT = CLIENT_ROOT / "robot_vision"
LINGBOT_PROJECT_ROOT = CODE_ROOT / "lingbot-vla"

for path in (ROBOT_VISION_ROOT, LINGBOT_PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


ROBOT_IP = os.environ.get("REALMAN_IP", "192.168.1.18")
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2

COLOR_WIDTH = 640
COLOR_HEIGHT = 480
COLOR_FPS = 30

DEFAULT_IMAGE_KEYS = (
    "observation.images.cam_high",
    "observation.images.cam_left_wrist",
    "observation.images.cam_right_wrist",
)


def import_msgpack_tools():
    try:
        import msgpack
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency: msgpack. Install in the local env with: "
            "python -m pip install msgpack"
        ) from exc

    def pack_array(obj):
        if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"Unsupported dtype: {obj.dtype}")
        if isinstance(obj, np.ndarray):
            return {
                b"__ndarray__": True,
                b"data": obj.tobytes(),
                b"dtype": obj.dtype.str,
                b"shape": obj.shape,
            }
        if isinstance(obj, np.generic):
            return {
                b"__npgeneric__": True,
                b"data": obj.item(),
                b"dtype": obj.dtype.str,
            }
        return obj

    def unpack_array(obj):
        if b"__ndarray__" in obj:
            return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
        if b"__npgeneric__" in obj:
            return np.dtype(obj[b"dtype"]).type(obj[b"data"])
        return obj

    packer = functools.partial(msgpack.Packer, default=pack_array)
    unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)
    return packer, unpackb


class PolicyClient:
    def __init__(self, host: str, port: int):
        try:
            import websockets.exceptions
            import websockets.sync.client
        except ImportError as exc:
            raise RuntimeError(
                "Missing dependency: websockets. Install in the local env with: "
                "python -m pip install websockets"
            ) from exc

        packer, unpackb = import_msgpack_tools()
        self._ws_client = websockets.sync.client
        self._ws_exc = websockets.exceptions
        self._packer = packer()
        self._unpackb = unpackb
        self._uri = f"ws://{host}:{port}"
        self._ws = None
        self._robo_name: str | None = None
        self.metadata: dict = {}
        print(f"Connecting policy server: {self._uri}")
        self._connect()

    def _connect(self) -> None:
        last_exc: BaseException | None = None
        for attempt in range(1, 6):
            try:
                self._ws = self._ws_client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    proxy=None,
                    open_timeout=30,
                    ping_interval=None,
                    ping_timeout=None,
                )
                self.metadata = self._unpackb(self._ws.recv())
                print(f"Connected. Server metadata: {self.metadata}")
                return
            except (TimeoutError, ConnectionRefusedError, OSError) as exc:
                last_exc = exc
                print(f"  policy connect attempt {attempt}/5 failed: {exc!r}")
                time.sleep(2 * attempt)
        raise RuntimeError(
            f"Cannot complete WebSocket handshake to {self._uri}. "
            "Confirm AutoDL TCP tunnel maps Windows/WSL 127.0.0.1:6006 to the "
            "policy process, the server was started after `cd /root/robot_vision/lingbot-vla`, "
            "and HTTP_PROXY is not intercepting localhost."
        ) from last_exc

    def _reconnect(self, reason: BaseException) -> None:
        print(f"  policy websocket dropped ({reason!r}); reconnecting")
        try:
            if self._ws is not None:
                self._ws.close()
        except Exception:
            pass
        self._ws = None
        time.sleep(1.0)
        self._connect()
        if self._robo_name:
            print(f"  re-sending reset for {self._robo_name}")
            self._infer_once({"reset": True, "robo_name": self._robo_name})

    def _infer_once(self, observation: dict) -> dict:
        if self._ws is None:
            raise RuntimeError("policy websocket is not connected")
        self._ws.send(self._packer.pack(observation))
        response = self._ws.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Policy server returned error:\n{response}")
        return self._unpackb(response)

    def infer(self, observation: dict) -> dict:
        last_exc: BaseException | None = None
        closed = (
            self._ws_exc.ConnectionClosed,
            self._ws_exc.ConnectionClosedError,
            self._ws_exc.ConnectionClosedOK,
            TimeoutError,
            OSError,
        )
        for attempt in range(1, 4):
            try:
                return self._infer_once(observation)
            except closed as exc:
                last_exc = exc
                if attempt >= 3:
                    break
                self._reconnect(exc)
        raise RuntimeError(
            f"Policy websocket closed during infer ({self._uri}): {last_exc!r}"
        ) from last_exc

    def reset(self, robo_name: str) -> None:
        self._robo_name = robo_name
        response = self.infer({"reset": True, "robo_name": robo_name})
        print(f"Server reset response: {summarize_value(response)}")

    def close(self) -> None:
        if self._ws is None:
            return
        try:
            self._ws.close()
        except Exception:
            pass
        self._ws = None


class RealSenseColorCamera:
    def __init__(self, width: int = COLOR_WIDTH, height: int = COLOR_HEIGHT, fps: int = COLOR_FPS):
        import cv2
        import pyrealsense2 as rs

        self.cv2 = cv2
        self.rs = rs
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
        self.pipeline.start(self.config)

    def _color_to_rgb(self, frames) -> np.ndarray | None:
        color_frame = frames.get_color_frame()
        if not color_frame:
            return None
        bgr = np.asanyarray(color_frame.get_data())
        return self.cv2.cvtColor(bgr, self.cv2.COLOR_BGR2RGB)

    def _restart(self) -> None:
        try:
            self.pipeline.stop()
        except Exception:
            pass
        time.sleep(0.3)
        self.pipeline.start(self.config)
        for _ in range(8):
            try:
                self.pipeline.wait_for_frames(2000)
            except Exception:
                break

    def read_rgb(self, timeout_ms: int = 5000, retries: int = 5) -> np.ndarray:
        last_error: Exception | None = None
        for attempt in range(max(1, retries)):
            try:
                frames = self.pipeline.wait_for_frames(timeout_ms)
                image = self._color_to_rgb(frames)
                if image is not None:
                    return image
                last_error = RuntimeError("RealSense color frame is not available")
            except Exception as exc:
                last_error = exc
            print(f"[WARN] RealSense read failed ({last_error}); retry {attempt + 1}/{retries}")
            if attempt + 1 < retries:
                self._restart()
        raise RuntimeError(f"RealSense frame did not arrive after {retries} retries: {last_error}") from last_error

    def close(self) -> None:
        try:
            self.pipeline.stop()
        except Exception:
            pass


class RealManStateReader:
    def __init__(self, ip: str, port: int, level: int):
        from Robotic_Arm.rm_robot_interface import RoboticArm, rm_thread_mode_e

        self.arm = RoboticArm(rm_thread_mode_e(ROBOT_THREAD_MODE))
        self.handle = self.arm.rm_create_robot_arm(ip, port, level)
        if self.handle.id == -1:
            raise RuntimeError(f"Failed to connect robot arm: {ip}:{port}")
        print(f"Connected robot arm, handle id: {self.handle.id}")

    def read(self) -> tuple[list[float], list[float], dict]:
        ret, state = self.arm.rm_get_current_arm_state()
        if ret != 0:
            raise RuntimeError(f"Failed to read current arm state, ret={ret}, state={state}")
        pose = [float(value) for value in state.get("pose", [])[:6]]
        joints = [float(value) for value in state.get("joint", [])]
        if len(pose) < 6:
            raise RuntimeError(f"Invalid pose from robot state: {state}")
        return pose, joints, state

    def read_gripper_position(self) -> float:
        ret, gripper_state = self.arm.rm_get_gripper_state()
        if ret != 0:
            raise RuntimeError(f"Failed to read gripper state, ret={ret}, state={gripper_state}")
        for key in ("actpos", "position", "pos"):
            if key in gripper_state:
                return float(gripper_state[key])
        raise RuntimeError(f"Invalid gripper state: {gripper_state}")

    def close(self) -> None:
        time.sleep(0.2)
        self.arm.rm_delete_robot_arm()
        print("Disconnected robot arm")


def build_state_vector(pose: list[float], joints: list[float], state_source: str, state_dim: int, gripper_pos: float | None = None) -> np.ndarray:
    state = np.zeros((state_dim,), dtype=np.float32)
    if state_source == "pose":
        values = np.asarray(pose, dtype=np.float32)
    elif state_source == "joint_deg":
        values = np.asarray(joints, dtype=np.float32)
    elif state_source == "joint_rad":
        values = np.deg2rad(np.asarray(joints, dtype=np.float32))
    else:
        raise ValueError(f"Unsupported state source: {state_source}")

    count = min(state_dim, values.shape[0])
    state[:count] = values[:count]
    if gripper_pos is not None and state_dim > count:
        state[count] = float(gripper_pos)
    return state


def build_observation(
    rgb_image: np.ndarray,
    state_vector: np.ndarray,
    task: str,
    image_keys: tuple[str, ...],
) -> dict:
    observation = {
        "observation.state": state_vector.astype(np.float32),
        "task": task,
    }
    for key in image_keys:
        observation[key] = rgb_image
    return observation


def summarize_value(value) -> str:
    if isinstance(value, np.ndarray):
        return f"ndarray(shape={value.shape}, dtype={value.dtype}, min={value.min():.5f}, max={value.max():.5f})"
    if isinstance(value, dict):
        parts = []
        for key, item in value.items():
            parts.append(f"{key}: {summarize_value(item)}")
        return "{" + ", ".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], (int, float, np.number)):
            preview = ", ".join(f"{float(v):.5f}" for v in value[:8])
            suffix = "..." if len(value) > 8 else ""
            return f"[{preview}{suffix}] len={len(value)}"
        return f"{type(value).__name__}(len={len(value)})"
    return repr(value)


def parse_image_keys(raw: str) -> tuple[str, ...]:
    keys = tuple(part.strip() for part in raw.split(",") if part.strip())
    if not keys:
        raise ValueError("At least one image key is required")
    return keys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local LingBot-VLA dry-run client. It never commands robot motion.")
    parser.add_argument("--host", default="127.0.0.1", help="Policy server host. Use 127.0.0.1 when SSH tunnel is active.")
    parser.add_argument("--port", type=int, default=8006)
    parser.add_argument("--robo-name", default="robotwin", help="Robot config name on policy server, without .yaml")
    parser.add_argument("--task", default="pick up the pen", help="Language instruction sent to the policy")
    parser.add_argument("--count", type=int, default=1, help="Number of inference requests")
    parser.add_argument("--interval", type=float, default=0.5, help="Seconds between inference requests")
    parser.add_argument("--dry-run", action="store_true", help="Read camera/robot state and print observation only; do not connect server")
    parser.add_argument("--state-source", choices=["pose", "joint_deg", "joint_rad"], default="joint_deg")
    parser.add_argument("--state-dim", type=int, default=14, help="Length of observation.state sent to policy")
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--robot-port", type=int, default=ROBOT_PORT)
    parser.add_argument("--level", type=int, default=ROBOT_LEVEL)
    parser.add_argument("--image-keys", default=",".join(DEFAULT_IMAGE_KEYS))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_keys = parse_image_keys(args.image_keys)

    camera = None
    robot = None
    client = None
    try:
        camera = RealSenseColorCamera()
        robot = RealManStateReader(args.ip, args.robot_port, args.level)

        if not args.dry_run:
            client = PolicyClient(args.host, args.port)
            client.reset(args.robo_name)
        else:
            print("Dry run mode: not connecting policy server.")

        for index in range(args.count):
            rgb = camera.read_rgb()
            pose, joints, raw_state = robot.read()
            gripper_pos = robot.read_gripper_position() if args.state_dim > len(joints) else None
            state_vector = build_state_vector(pose, joints, args.state_source, args.state_dim, gripper_pos)
            observation = build_observation(rgb, state_vector, args.task, image_keys)

            print(f"\nRequest #{index + 1}")
            print(f"  task: {args.task}")
            print(f"  pose: {summarize_value(pose)}")
            print(f"  joints: {summarize_value(joints)}")
            if gripper_pos is not None:
                print(f"  gripper: {gripper_pos:.5f}")
            print(f"  observation.state: {summarize_value(state_vector)}")
            print(f"  image: {summarize_value(rgb)}")
            print(f"  image_keys: {image_keys}")

            if client is not None:
                action = client.infer(observation)
                print(f"  policy action: {summarize_value(action)}")
                print("  robot motion: disabled; no command was sent to the arm")

            if index + 1 < args.count:
                time.sleep(args.interval)

    except KeyboardInterrupt:
        print("Interrupted by user.")
    finally:
        if client is not None:
            client.close()
        if camera is not None:
            camera.close()
        if robot is not None:
            robot.close()


if __name__ == "__main__":
    main()

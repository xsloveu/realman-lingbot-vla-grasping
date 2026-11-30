from __future__ import annotations

import argparse
import math
import os
import select
import signal
import sys
import termios
import threading
import time
import tty
from contextlib import contextmanager, nullcontext, redirect_stdout
from pathlib import Path
from typing import Any


def find_ws_root(start: Path) -> Path:
    for candidate in (start, *start.parents):
        if (candidate / "tools" / "RM_API2" / "Python").exists():
            return candidate
    raise RuntimeError("Could not locate ws root containing tools/RM_API2/Python")


SCRIPT_DIR = Path(__file__).resolve().parent
WS_ROOT = find_ws_root(SCRIPT_DIR)
RM_API2_PYTHON = WS_ROOT / "tools" / "RM_API2" / "Python"
for path in (RM_API2_PYTHON, WS_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

ROBOT_IP = "192.168.1.18"
ROBOT_PORT = 8080
ROBOT_LEVEL = 3
ROBOT_THREAD_MODE = 2
DEFAULT_MOVE_SPEED = 15
DEFAULT_MOVE_BLOCK = 1
DEFAULT_MIN_MOVE_INTERVAL_S = 0.20
DEFAULT_MIN_GRIPPER_INTERVAL_S = 0.30
DEFAULT_GRIPPER_SPEED = 50
DEFAULT_GRIPPER_FORCE = 25
DEFAULT_GRIPPER_BAUDRATE = 115200
DEFAULT_GRIPPER_TIMEOUT_S = 5
DEFAULT_TOOL_VOLTAGE = 3
DEFAULT_GRIPPER_BACKEND = "changingtek-modbus"
DEFAULT_RM_PLUS_POSITION_ADDR = 1025
DEFAULT_GRIPPER_OPEN = 0
DEFAULT_GRIPPER_CLOSE = 9000
DEFAULT_GRIPPER_STEP = 500
DEFAULT_CHANGINGTEK_RM_PORT = 1
DEFAULT_CHANGINGTEK_TIMEOUT_100MS = 5
DEFAULT_CHANGINGTEK_ACCEL = 60
DEFAULT_CHANGINGTEK_DECEL = 60
DEFAULT_GRIPPER_MIN = 0
DEFAULT_GRIPPER_MAX = 9000

SAFE_X_RANGE = (0.02682, 0.44073)
SAFE_Y_RANGE = (-0.42370, 0.01000)
SAFE_Z_RANGE = (0.02, 0.70)

DEFAULT_START_POSE = [0.25, -0.20, 0.25, 3.14, 0.0, 0.0]


def parse_floats(text: str, expected: int) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if len(values) != expected:
        raise argparse.ArgumentTypeError(f"expected {expected} comma‑separated floats")
    return values


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def fmt_pose(pose: list[float]) -> str:
    return "[" + ", ".join(f"{value:.4f}" for value in pose) + "]"


def pose_is_safe(pose: list[float]) -> tuple[bool, str]:
    x, y, z = pose[:3]
    if not (SAFE_X_RANGE[0] <= x <= SAFE_X_RANGE[1]):
        return False, f"x={x:.4f} out of range {SAFE_X_RANGE}"
    if not (SAFE_Y_RANGE[0] <= y <= SAFE_Y_RANGE[1]):
        return False, f"y={y:.4f} out of range {SAFE_Y_RANGE}"
    if not (SAFE_Z_RANGE[0] <= z <= SAFE_Z_RANGE[1]):
        return False, f"z={z:.4f} out of range {SAFE_Z_RANGE}"
    return True, "ok"


def add_bool_optional(
    parser: argparse.ArgumentParser,
    name: str,
    *,
    default: bool,
    help: str | None = None,
) -> None:
    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(name, action=argparse.BooleanOptionalAction, default=default, help=help)
        return

    parser.add_argument(name, dest=name.lstrip("-").replace("-", "_"), action="store_true", default=default, help=help)
    parser.add_argument(
        "--no-" + name.lstrip("-"),
        dest=name.lstrip("-").replace("-", "_"),
        action="store_false",
        help=argparse.SUPPRESS,
    )


@contextmanager
def raw_terminal() -> Any:
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        yield
    finally:
        # 【兜底】一定会恢复终端，防止卡死无回显
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def read_key(timeout: float = 0.1) -> str | None:
    if not sys.stdin.isatty():
        raise RuntimeError("stdin is not a TTY; run this in an interactive terminal")
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return None
    ch = sys.stdin.read(1)
    # Ctrl+C 在raw模式下捕获
    if ch == "\x03":
        raise KeyboardInterrupt
    return ch


def coalesce_pending_keys(first_key: str) -> str:
    keys = [first_key]
    while True:
        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            break
        ch = sys.stdin.read(1)
        if ch == "\x03":
            raise KeyboardInterrupt
        keys.append(ch)

    for priority_key in ("q", "x", " "):
        if priority_key in keys:
            return priority_key
    return keys[-1]


class RobotKeyboardController:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dry_run = args.dry_run
        self.robot: Any | None = None
        self.handle = None
        self._ik_params_type: Any | None = None
        self.pose = list(args.start_pose)
        self.gripper_position = int(args.gripper_open)
        self.gripper_min = int(args.gripper_min)
        self.gripper_max = int(args.gripper_max)
        self._last_move_command_at = 0.0
        self._last_gripper_command_at = 0.0
        # 【新增】运动线程锁、全局退出标志
        self._motion_thread: threading.Thread | None = None
        self._exit_flag = False

        if not self.dry_run:
            self._connect()
            if not args.skip_motion_init:
                self.ensure_motion_ready()
            if not args.skip_gripper_init:
                self.ensure_gripper_ready()
            if not args.skip_pose_refresh:
                self.refresh_pose()

    def info(self, message: str) -> None:
        if self.args.verbose:
            print(message)

    def warn(self, message: str) -> None:
        print(message, file=sys.stderr)

    def _connect(self) -> None:
        try:
            from Robotic_Arm.rm_robot_interface import (
                RoboticArm,
                rm_inverse_kinematics_params_t,
                rm_thread_mode_e,
            )
        except TypeError as exc:
            if "not subscriptable" in str(exc):
                raise RuntimeError(
                    "RM SDK import failed. This SDK uses Python 3.9/3.10+ type annotations; "
                    "please run this controller with python3.10+ instead of Ubuntu‑20.04's default python3.8."
                ) from exc
            raise

        self._ik_params_type = rm_inverse_kinematics_params_t
        log_context = nullcontext() if self.args.verbose else open(os.devnull, "w", encoding="utf‑8")
        with log_context as sink:
            stdout_context = nullcontext() if self.args.verbose else redirect_stdout(sink)
            with stdout_context:
                self.robot = RoboticArm(rm_thread_mode_e(self.args.thread_mode))
        try:
            self.robot.rm_set_timeout(self.args.sdk_timeout_ms)
            self.info(f"Set RM SDK timeout: {self.args.sdk_timeout_ms} ms")
        except Exception as exc:
            self.info(f"RM SDK timeout setup skipped: {exc}")
        for attempt in range(1, self.args.connect_retries + 1):
            self.info(f"Connecting to robot arm {self.args.ip}:{self.args.port} (attempt {attempt}/{self.args.connect_retries})")
            self.handle = self.robot.rm_create_robot_arm(self.args.ip, self.args.port, self.args.level)
            if self.handle and self.handle.id != -1:
                self.info(f"Connected to robot arm, handle id: {self.handle.id}")
                return
            self.warn(f"Connect attempt {attempt}/{self.args.connect_retries} failed")
            time.sleep(1.0)
        raise RuntimeError("Failed to connect to the robot arm")

    def ensure_motion_ready(self) -> None:
        assert self.robot is not None
        try:
            power_ret, power_state = self.robot.rm_get_arm_power_state()
            self.info(f"Power state: ret={power_ret}, state={power_state}")
            if power_state != 1:
                ret = self.robot.rm_set_arm_power(1)
                self.info(f"Set arm power on: ret={ret}")
        except Exception as exc:
            self.warn(f"Warning: arm power query failed: {exc}")

        try:
            mode_ret, run_mode = self.robot.rm_get_arm_run_mode()
            self.info(f"Run mode: ret={mode_ret}, mode={run_mode}")
            if run_mode != 1:
                ret = self.robot.rm_set_arm_run_mode(1)
                self.info(f"Set arm run mode to real: ret={ret}")
        except Exception as exc:
            self.warn(f"Warning: arm run mode query failed: {exc}")

    def ensure_gripper_ready(self) -> None:
        assert self.robot is not None
        try:
            ret = self.robot.rm_set_tool_voltage(self.args.tool_voltage)
            self.info(f"Set tool voltage: ret={ret}, value={self.args.tool_voltage}")
        except Exception as exc:
            self.warn(f"Warning: tool voltage setup failed: {exc}")

        if self.args.gripper_backend == "rm-plus":
            self.ensure_rm_plus_ready()
            return

        if self.args.gripper_backend == "changingtek-modbus":
            self.ensure_changingtek_modbus_ready()
            return

        try:
            ret = self.robot.rm_set_tool_rs485_mode(2, self.args.gripper_baudrate)
            self.info(f"Set tool RS485 gripper mode: ret={ret}, baudrate={self.args.gripper_baudrate}")
            if ret != 0:
                self.warn("Warning: tool RS485 gripper mode was not accepted; check controller generation and baudrate")
        except AttributeError:
            try:
                state = self.robot.rm_get_tool_rs485_mode()
                self.info(f"Tool RS485 mode query fallback: {state}")
            except Exception:
                pass
            self.warn("Warning: rm_set_tool_rs485_mode is unavailable in this SDK; gripper control may need controller‑side setup")
        except Exception as exc:
            self.warn(f"Warning: tool RS485 setup failed: {exc}")

        try:
            if hasattr(self.robot, "rm_get_tool_rs485_mode_v4"):
                ret, state = self.robot.rm_get_tool_rs485_mode_v4()
                self.info(f"Tool RS485 mode: ret={ret}, state={state}")
        except Exception as exc:
            self.info(f"Tool RS485 mode query skipped: {exc}")

    def ensure_changingtek_modbus_ready(self) -> None:
        assert self.robot is not None
        ret = self.robot.rm_set_modbus_mode(
            int(self.args.changingtek_rm_port),
            int(self.args.gripper_baudrate),
            int(self.args.changingtek_timeout_100ms),
        )
        if ret != 0:
            raise RuntimeError(
                f"rm_set_modbus_mode failed: ret={ret}, port={self.args.changingtek_rm_port}, "
                f"baudrate={self.args.gripper_baudrate}"
            )
        self._changingtek_modbus_enabled = True
        print(
            f"Changingtek tool modbus mode ret={ret}, "
            f"port={self.args.changingtek_rm_port}, baudrate={self.args.gripper_baudrate}"
        )
        for address, value in (
            (0x0104, self.args.gripper_speed),
            (0x0105, self.args.gripper_force),
            (0x0106, self.args.changingtek_accel),
            (0x0107, self.args.changingtek_decel),
        ):
            write_ret = self._write_changingtek_register(address, int(value), retries=2)
            if write_ret != 0:
                raise RuntimeError(f"Changingtek init write failed address=0x{address:04X}, ret={write_ret}")

    def _write_changingtek_register(self, address: int, value: int, retries: int = 1) -> int:
        assert self.robot is not None
        from Robotic_Arm.rm_robot_interface import rm_peripheral_read_write_params_t

        params = rm_peripheral_read_write_params_t(
            int(self.args.changingtek_rm_port),
            int(address),
            int(self.args.gripper_slave_id),
            1,
        )
        last_ret = 0
        for attempt in range(retries + 1):
            last_ret = self.robot.rm_write_single_register(params, int(value) & 0xFFFF)
            if last_ret == 0:
                return 0
            if attempt < retries:
                time.sleep(0.015)
        self.warn(f"Changingtek write failed address=0x{address:04X}, value={value}, ret={last_ret}")
        return last_ret

    def set_changingtek_position(self, position: int) -> bool:
        target = int(clamp(position, self.gripper_min, self.gripper_max))
        hi = (target >> 16) & 0xFFFF
        lo = target & 0xFFFF
        for address, value in ((0x0102, hi), (0x0103, lo), (0x0108, 1)):
            ret = self._write_changingtek_register(address, value, retries=1)
            if ret != 0:
                return False
        self.gripper_position = target
        return True

    def ensure_rm_plus_ready(self) -> None:
        assert self.robot is not None
        if not hasattr(self.robot, "rm_get_rm_plus_mode"):
            self.warn("Warning: RM_ARM+/RM_PLUS API is unavailable in this SDK; use --gripper-backend rm-sdk or update RM_API2")
            return

        try:
            ret, mode = self.robot.rm_get_rm_plus_mode()
            self.info(f"RM_PLUS mode: ret={ret}, mode={mode}")
            if ret == 0 and mode != self.args.gripper_baudrate:
                set_ret = self.robot.rm_set_rm_plus_mode(self.args.gripper_baudrate)
                self.info(f"Set RM_PLUS mode: ret={set_ret}, baudrate={self.args.gripper_baudrate}")
        except Exception as exc:
            self.warn(f"Warning: RM_PLUS mode setup/query failed: {exc}")

        try:
            ret, base_info = self.robot.rm_get_rm_plus_base_info()
            if ret == 0:
                self.info(f"RM_PLUS base info: {base_info}")
                pos_low = base_info.get("pos_low")
                pos_up = base_info.get("pos_up")
                if isinstance(pos_low, list) and pos_low:
                    self.gripper_min = int(pos_low[0])
                if isinstance(pos_up, list) and pos_up:
                    self.gripper_max = int(pos_up[0])
                self.gripper_position = int(clamp(self.gripper_position, self.gripper_min, self.gripper_max))
                self.info(f"RM_PLUS gripper range: {self.gripper_min}..{self.gripper_max}")
            else:
                self.warn(f"Warning: RM_PLUS base info query failed: ret={ret}")
        except Exception as exc:
            self.warn(f"Warning: RM_PLUS base info query failed: {exc}")

    def refresh_pose(self) -> list[float]:
        if self.dry_run:
            return list(self.pose)
        assert self.robot is not None
        try:
            ret, state = self.robot.rm_get_current_arm_state()
            if ret == 0:
                pose = state.get("pose")
                if isinstance(pose, list) and len(pose) >= 6:
                    self.pose = [float(v) for v in pose[:6]]
                    return list(self.pose)
        except Exception as exc:
            self.warn(f"Warning: refresh pose failed: {exc}")
        return list(self.pose)

    def current_joints(self) -> list[float]:
        if self.dry_run:
            return [0.0] * 7
        assert self.robot is not None
        try:
            ret, joints = self.robot.rm_get_joint_degree()
            if ret == 0 and isinstance(joints, list):
                padded = list(joints[:7])
                if len(padded) < 7:
                    padded.extend([0.0] * (7 - len(padded)))
                return padded
        except Exception as exc:
            self.warn(f"Warning: joint query failed: {exc}")
        return [0.0] * 7

    def print_state(self) -> None:
        pose = self.refresh_pose()
        print(f"Pose: {fmt_pose(pose)}")
        if not self.dry_run:
            assert self.robot is not None
            try:
                ret, state = self.robot.rm_get_current_arm_state()
                print(f"State ret={ret}, joints={state.get('joint')}, err={state.get('err')}")
            except Exception as exc:
                self.warn(f"Warning: state query failed: {exc}")
        print(f"Gripper position cache: {self.gripper_position}")

    def _solve_ik(self, pose: list[float]) -> list[float] | None:
        if self.dry_run:
            return [0.0] * 7
        assert self.robot is not None
        assert self._ik_params_type is not None
        current_joints = self.current_joints()
        try:
            params = self._ik_params_type(current_joints, pose, 1)
            ret, ik_joints = self.robot.rm_algo_inverse_kinematics(params)
            if ret == 0:
                return list(ik_joints)
            self.warn(f"IK failed: ret={ret}, pose={fmt_pose(pose)}")
        except Exception as exc:
            self.warn(f"Warning: IK solve failed: {exc}")
        return None

    def _rate_limit(self, last_command_at: float, min_interval_s: float, label: str) -> tuple[bool, float]:
        now = time.monotonic()
        elapsed = now - last_command_at
        if elapsed < min_interval_s:
            self.info(f"Drop {label} command: rate limited ({elapsed:.3f}s < {min_interval_s:.3f}s)")
            return False, last_command_at
        return True, now

    def _move_worker(self, dx, dy, dz, drx, dry, drz):
        """后台线程执行阻塞运动指令"""
        allowed, command_time = self._rate_limit(
            self._last_move_command_at,
            self.args.min_move_interval_s,
            "move",
        )
        if not allowed:
            return False

        current_pose = self.refresh_pose() if self.args.refresh_before_move else list(self.pose)
        target_pose = [
            current_pose[0] + dx,
            current_pose[1] + dy,
            current_pose[2] + dz,
            current_pose[3] + drx,
            current_pose[4] + dry,
            current_pose[5] + drz,
        ]
        safe, reason = pose_is_safe(target_pose)
        if self.args.safe_workspace and not safe:
            self.warn(f"Refuse move: {reason}")
            return False

        if self.dry_run:
            self.pose = target_pose
            self.info(f"[dry‑run] target pose: {fmt_pose(target_pose)}")
            return True

        assert self.robot is not None
        ret = -1
        if self.args.motion_method == "movel":
            ret = self.robot.rm_movel(
                target_pose,
                self.args.speed,
                self.args.blend_radius,
                self.args.trajectory_connect,
                self.args.move_block,
            )
        else:
            ik_joints = self._solve_ik(target_pose)
            if ik_joints is None:
                return False
            ret = self.robot.rm_movej(
                ik_joints,
                self.args.speed,
                self.args.blend_radius,
                self.args.trajectory_connect,
                self.args.move_block,
            )
        if ret != 0:
            self.warn(f"{self.args.motion_method} failed: ret={ret}, target={fmt_pose(target_pose)}")
            return False
        self._last_move_command_at = command_time
        if self.args.move_block:
            self.pose = target_pose
        else:
            self.refresh_pose()
        self.info(f"Moved to: {fmt_pose(target_pose)}")
        return True

    def move_relative(self, dx: float, dy: float, dz: float, drx: float, dry: float, drz: float) -> bool:
        # 如果上一次运动线程还没跑完，忽略新按键
        if self._motion_thread and self._motion_thread.is_alive():
            return False
        self._motion_thread = threading.Thread(
            target=self._move_worker,
            args=(dx, dy, dz, drx, dry, drz),
            daemon=True
        )
        self._motion_thread.start()
        return True

    def set_gripper_position(self, position: int) -> bool:
        allowed, command_time = self._rate_limit(
            self._last_gripper_command_at,
            self.args.min_gripper_interval_s,
            "gripper",
        )
        if not allowed:
            return False

        position = int(clamp(position, self.gripper_min, self.gripper_max))
        if self.dry_run:
            self.info(f"[dry‑run] gripper position -> {position}")
            self.gripper_position = position
            self._last_gripper_command_at = command_time
            return True
        assert self.robot is not None
        try:
            if self.args.gripper_backend == "changingtek-modbus":
                ok = self.set_changingtek_position(position)
                if ok:
                    self._last_gripper_command_at = command_time
                    self.info(f"Changingtek gripper position: {position}")
                return ok

            if self.args.gripper_backend == "rm-plus":
                if hasattr(self.robot, "rm_set_hand_follow_pos") and not self.args.rm_plus_force_reg:
                    ret = self.robot.rm_set_hand_follow_pos([position, 0, 0, 0, 0, 0], self.args.gripper_block)
                    command_desc = f"follow_pos=[{position},0,0,0,0,0], block={self.args.gripper_block}"
                else:
                    ret = self.robot.rm_set_rm_plus_reg(self.args.rm_plus_position_addr, 1, [position])
                    command_desc = f"reg addr={self.args.rm_plus_position_addr}, data=[{position}]"
                if ret != 0:
                    self.warn(
                        f"RM_PLUS set gripper position failed: ret={ret}, {command_desc}"
                    )
                else:
                    self.info(f"RM_PLUS gripper position: {command_desc}")
                    self.gripper_position = position
                    self._last_gripper_command_at = command_time
                return ret == 0

            ret = self.robot.rm_set_gripper_position(position, self.args.gripper_block, self.args.gripper_timeout_s)
            if ret != 0:
                self.warn(f"Set gripper position failed: ret={ret}, position={position}")
            else:
                self.info(f"Set gripper position: ret={ret}, position={position}")
                self.gripper_position = position
                self._last_gripper_command_at = command_time
            return ret == 0
        except Exception as exc:
            self.warn(f"Warning: set gripper position failed: {exc}")
            return False

    def open_gripper(self) -> bool:
        if self.args.gripper_backend in ("rm-plus", "changingtek-modbus"):
            return self.set_gripper_position(self.args.gripper_open)

        allowed, command_time = self._rate_limit(
            self._last_gripper_command_at,
            self.args.min_gripper_interval_s,
            "gripper",
        )
        if not allowed:
            return False

        if self.dry_run:
            self.gripper_position = self.args.gripper_open
            self._last_gripper_command_at = command_time
            self.info("[dry‑run] gripper release")
            return True
        assert self.robot is not None
        try:
            ret = self.robot.rm_set_gripper_release(
                self.args.gripper_speed,
                self.args.gripper_block,
                self.args.gripper_timeout_s,
            )
            if ret != 0:
                self.warn(f"Open gripper failed: ret={ret}")
            else:
                self.gripper_position = self.args.gripper_open
                self._last_gripper_command_at = command_time
                self.info(f"Open gripper: ret={ret}")
            return ret == 0
        except Exception as exc:
            self.warn(f"Warning: open gripper failed: {exc}")
            return False

    def close_gripper(self) -> bool:
        if self.args.gripper_backend in ("rm-plus", "changingtek-modbus"):
            return self.set_gripper_position(self.args.gripper_close)

        allowed, command_time = self._rate_limit(
            self._last_gripper_command_at,
            self.args.min_gripper_interval_s,
            "gripper",
        )
        if not allowed:
            return False

        if self.dry_run:
            self.gripper_position = self.args.gripper_close
            self._last_gripper_command_at = command_time
            self.info("[dry‑run] gripper pick")
            return True
        assert self.robot is not None
        try:
            ret = self.robot.rm_set_gripper_pick_on(
                self.args.gripper_speed,
                self.args.gripper_force,
                self.args.gripper_block,
                self.args.gripper_timeout_s,
            )
            if ret != 0:
                self.warn(f"Close gripper failed: ret={ret}")
            else:
                self.gripper_position = self.args.gripper_close
                self._last_gripper_command_at = command_time
                self.info(f"Close gripper: ret={ret}")
            return ret == 0
        except Exception as exc:
            self.warn(f"Warning: close gripper failed: {exc}")
            return False

    def gripper_state(self) -> None:
        if self.dry_run:
            print(f"[dry‑run] gripper cache position={self.gripper_position}")
            return
        assert self.robot is not None
        try:
            if self.args.gripper_backend == "changingtek-modbus":
                print(
                    "Changingtek gripper target cache: "
                    f"position={self.gripper_position}, range={self.gripper_min}..{self.gripper_max}, "
                    f"port={self.args.changingtek_rm_port}, slave={self.args.gripper_slave_id}"
                )
                return

            if self.args.gripper_backend == "rm-plus":
                ret_mode, mode = self.robot.rm_get_rm_plus_mode()
                ret_base, base_info = self.robot.rm_get_rm_plus_base_info()
                ret_state, state_info = self.robot.rm_get_rm_plus_state_info()
                print(f"RM_PLUS mode: ret={ret_mode}, mode={mode}")
                print(f"RM_PLUS base: ret={ret_base}, data={base_info}")
                print(f"RM_PLUS state: ret={ret_state}, data={state_info}")
                print(f"RM_PLUS target position cache: addr={self.args.rm_plus_position_addr}, position={self.gripper_position}")
                return

            ret, state = self.robot.rm_get_gripper_state()
            print(f"Gripper state: ret={ret}, state={state}")
        except Exception as exc:
            self.warn(f"Warning: gripper state query failed: {exc}")

    def stop_arm(self) -> None:
        if self.dry_run:
            print("[dry‑run] stop")
            return
        assert self.robot is not None
        try:
            ret = self.robot.rm_set_arm_stop()
            self.info(f"Stop arm: ret={ret}")
        except Exception as exc:
            self.warn(f"Warning: stop failed: {exc}")

    def disconnect(self) -> None:
        if self.dry_run or self.robot is None:
            return
        try:
            if self._changingtek_modbus_enabled:
                try:
                    self.robot.rm_close_modbus_mode(int(self.args.changingtek_rm_port))
                except Exception as exc:
                    self.info(f"Close Changingtek modbus skipped: {exc}")
                self._changingtek_modbus_enabled = False
            ret = self.robot.rm_delete_robot_arm()
            self.info(f"Disconnect ret={ret}")
        except Exception as exc:
            self.warn(f"Warning: disconnect failed: {exc}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Keyboard teleop for RealMan arm + gripper.")
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--port", type=int, default=ROBOT_PORT)
    parser.add_argument("--level", type=int, default=ROBOT_LEVEL)
    parser.add_argument("--thread-mode", type=int, default=ROBOT_THREAD_MODE)
    parser.add_argument("--speed", type=int, default=DEFAULT_MOVE_SPEED)
    parser.add_argument("--step", type=float, default=0.01, help="Linear step in meters.")
    parser.add_argument("--rot-step-deg", type=float, default=5.0, help="Rotation step in degrees.")
    parser.add_argument("--motion-method", choices=("movel", "movej"), default="movel", help="movel avoids one joint query and local IK per keypress.")
    parser.add_argument("--move-block", type=int, choices=(0, 1), default=DEFAULT_MOVE_BLOCK, help="0 sends motion commands asynchronously; 1 waits until arrival.")
    parser.add_argument("--trajectory-connect", type=int, choices=(0, 1), default=0)
    parser.add_argument("--blend-radius", type=int, default=0, help="Motion blend radius percentage, 0‑100.")
    add_bool_optional(parser, "--refresh-before-move", default=True, help="Query robot pose before every movement key.")
    parser.add_argument("--min-move-interval-s", type=float, default=DEFAULT_MIN_MOVE_INTERVAL_S, help="Minimum seconds between movement commands.")
    parser.add_argument("--gripper-speed", type=int, default=DEFAULT_GRIPPER_SPEED)
    parser.add_argument("--gripper-force", type=int, default=DEFAULT_GRIPPER_FORCE)
    parser.add_argument("--gripper-baudrate", type=int, default=DEFAULT_GRIPPER_BAUDRATE)
    parser.add_argument("--changingtek-rm-port", type=int, default=DEFAULT_CHANGINGTEK_RM_PORT)
    parser.add_argument("--gripper-slave-id", type=int, default=1)
    parser.add_argument("--changingtek-timeout-100ms", type=int, default=DEFAULT_CHANGINGTEK_TIMEOUT_100MS)
    parser.add_argument("--changingtek-accel", type=int, default=DEFAULT_CHANGINGTEK_ACCEL)
    parser.add_argument("--changingtek-decel", type=int, default=DEFAULT_CHANGINGTEK_DECEL)
    parser.add_argument(
        "--gripper-backend",
        choices=("changingtek-modbus", "rm-plus", "rm-sdk"),
        default=DEFAULT_GRIPPER_BACKEND,
        help="changingtek-modbus uses the RealMan tool Modbus port; rm-plus uses RM_ARM+ hand; rm-sdk uses native gripper APIs.",
    )
    parser.add_argument(
        "--rm-plus-position-addr",
        type=int,
        default=DEFAULT_RM_PLUS_POSITION_ADDR,
        help="RM_ARM+ register address used only with --rm-plus-force-reg.",
    )
    parser.add_argument(
        "--rm-plus-force-reg",
        action="store_true",
        help="Force legacy rm_set_rm_plus_reg writes instead of rm_set_hand_follow_pos.",
    )
    parser.add_argument("--gripper-timeout-s", type=int, default=DEFAULT_GRIPPER_TIMEOUT_S, help="Gripper timeout in seconds when --gripper-block is used.")
    parser.add_argument("--gripper-timeout-ms", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--gripper-block", action="store_true", help="Wait until gripper reaches target. Default is non‑blocking.")
    parser.add_argument("--min-gripper-interval-s", type=float, default=DEFAULT_MIN_GRIPPER_INTERVAL_S, help="Minimum seconds between gripper commands.")
    parser.add_argument("--gripper-open", type=int, default=DEFAULT_GRIPPER_OPEN)
    parser.add_argument("--gripper-close", type=int, default=DEFAULT_GRIPPER_CLOSE)
    parser.add_argument("--gripper-step", type=int, default=DEFAULT_GRIPPER_STEP)
    parser.add_argument("--gripper-min", type=int, default=DEFAULT_GRIPPER_MIN)
    parser.add_argument("--gripper-max", type=int, default=DEFAULT_GRIPPER_MAX)
    parser.add_argument("--tool-voltage", type=int, default=DEFAULT_TOOL_VOLTAGE)
    parser.add_argument("--connect-retries", type=int, default=5)
    parser.add_argument("--sdk-timeout-ms", type=int, default=1000, help="RM SDK command receive timeout in milliseconds.")
    parser.add_argument("--start-pose", type=parse_floats, default=list(DEFAULT_START_POSE), help="Dry‑run pose: x,y,z,rx,ry,rz")
    parser.add_argument("--dry-run", action="store_true", help="Do not connect to the robot arm.")
    parser.add_argument(
        "--test-gripper",
        choices=("state", "plus-state", "open", "close", "cycle"),
        help="Run one gripper test command and exit without entering keyboard control.",
    )
    parser.add_argument("--skip-gripper-init", action="store_true", help="Skip tool voltage and RS485 setup.")
    parser.add_argument("--skip-motion-init", action="store_true", help="Do not query/power/set run mode for the arm.")
    parser.add_argument("--skip-pose-refresh", action="store_true", help="Do not query current arm pose at startup.")
    add_bool_optional(parser, "--safe-workspace", default=True)
    parser.add_argument("--verbose", action="store_true", help="Print successful commands and setup details.")
    return parser


def print_help() -> None:
    print("Keys:")
    print("  w/s  x + / -")
    print("  a/d  y + / -")
    print("  r/f  z + / -")
    print("  i/k  rx + / -")
    print("  j/l  ry + / -")
    print("  u/o  rz + / -")
    print("  [/]  gripper more closed / more open")
    print("  g    close gripper with force")
    print("  v    open gripper")
    print("  p    print arm state")
    print("  t    print gripper state")
    print("  x or space  stop arm (Emergency‑stop)")
    print("  h/?  help")
    print("  q    quit")
    print("Defaults: blocking motion run in background‑thread, main‑thread always responsive.")


def main() -> None:
    args = build_parser().parse_args()
    if args.gripper_timeout_ms is not None:
        args.gripper_timeout_s = max(1, math.ceil(args.gripper_timeout_ms / 1000))
    args.rot_step = math.radians(args.rot_step_deg)
    if args.test_gripper:
        args.skip_motion_init = True
        args.skip_pose_refresh = True
        if args.test_gripper == "cycle":
            args.gripper_block = True

    controller = RobotKeyboardController(args)
    stop = False

    def handle_sigint(signum: int, frame: Any) -> None:
        nonlocal stop
        print("\n[Ctrl+C detected] Exiting ...")
        stop = True

    signal.signal(signal.SIGINT, handle_sigint)

    if args.test_gripper:
        try:
            if args.test_gripper in ("state", "plus-state"):
                controller.gripper_state()
            elif args.test_gripper == "open":
                controller.open_gripper()
                time.sleep(0.3)
                controller.gripper_state()
            elif args.test_gripper == "close":
                controller.close_gripper()
                time.sleep(0.3)
                controller.gripper_state()
            elif args.test_gripper == "cycle":
                if controller.open_gripper():
                    time.sleep(1.0)
                    controller.close_gripper()
                controller.gripper_state()
        finally:
            controller.disconnect()
        return

    print_help()
    print(f"Ready. Press keys in the terminal. Cached pose: {fmt_pose(controller.pose)}")

    try:
        with raw_terminal():
            while not stop:
                try:
                    key = read_key(0.1)
                except KeyboardInterrupt:
                    print("\n[KeyboardInterrupt] Exit")
                    stop = True
                    break
                if key is None:
                    continue
                key = coalesce_pending_keys(key)

                if key == "q":
                    stop = True
                    break
                if key in ("h", "?"):
                    print_help()
                    continue
                if key == "p":
                    controller.print_state()
                    continue
                if key == "t":
                    controller.gripper_state()
                    continue
                if key == "w":
                    controller.move_relative(args.step, 0.0, 0.0, 0.0, 0.0, 0.0)
                    continue
                if key == "s":
                    controller.move_relative(-args.step, 0.0, 0.0, 0.0, 0.0, 0.0)
                    continue
                if key == "a":
                    controller.move_relative(0.0, args.step, 0.0, 0.0, 0.0, 0.0)
                    continue
                if key == "d":
                    controller.move_relative(0.0, -args.step, 0.0, 0.0, 0.0, 0.0)
                    continue
                if key == "r":
                    controller.move_relative(0.0, 0.0, args.step, 0.0, 0.0, 0.0)
                    continue
                if key == "f":
                    controller.move_relative(0.0, 0.0, -args.step, 0.0, 0.0, 0.0)
                    continue
                if key == "i":
                    controller.move_relative(0.0, 0.0, 0.0, args.rot_step, 0.0, 0.0)
                    continue
                if key == "k":
                    controller.move_relative(0.0, 0.0, 0.0, -args.rot_step, 0.0, 0.0)
                    continue
                if key == "j":
                    controller.move_relative(0.0, 0.0, 0.0, 0.0, args.rot_step, 0.0)
                    continue
                if key == "l":
                    controller.move_relative(0.0, 0.0, 0.0, 0.0, -args.rot_step, 0.0)
                    continue
                if key == "u":
                    controller.move_relative(0.0, 0.0, 0.0, 0.0, 0.0, args.rot_step)
                    continue
                if key == "o":
                    controller.move_relative(0.0, 0.0, 0.0, 0.0, 0.0, -args.rot_step)
                    continue
                if key == "[":
                    controller.set_gripper_position(controller.gripper_position - args.gripper_step)
                    continue
                if key == "]":
                    controller.set_gripper_position(controller.gripper_position + args.gripper_step)
                    continue
                if key == "g":
                    controller.close_gripper()
                    continue
                if key == "v":
                    controller.open_gripper()
                    continue
                if key in ("x", " "):
                    controller.stop_arm()
                    continue
    finally:
        print("\nExiting: sending stop‑arm command")
        controller.stop_arm()
        controller.disconnect()


if __name__ == "__main__":
    main()

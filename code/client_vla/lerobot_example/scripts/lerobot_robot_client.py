"""LingBot-VLA Robot Client for LeRobot.

基于 LeRobot 的 robot_client.py 改造，使用 WebSocket 与 LingBot-VLA 推理服务器通信。
保留了 LeRobot 的控制循环、动作队列、FPS 追踪等优秀设计，仅将 gRPC 替换为 WebSocket。

Example command:
```shell
python lerobot_robot_client \
    --robot.type=so100_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --task="Pick up the red cube" \
    --server_host=127.0.0.1 \
    --server_port=8006 \
    --robot_config_name=my_robot \
    --actions_per_chunk=25 \
    --fps=10
```
"""

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from pprint import pformat
from queue import Empty, Full, Queue
from typing import Any

import draccus
import numpy as np
import torch

# LeRobot imports
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    RobotConfig,
    make_robot_from_config,
)
from lerobot.robots.bi_so100_follower import BiSO100FollowerConfig  # noqa: F401
from lerobot.robots.bi_so101_follower import BiSO101FollowerConfig  # noqa: F401
from lerobot.robots.bi_so102_follower import BiSO102FollowerConfig  # noqa: F401
from lerobot.robots.so100_follower import SO100FollowerConfig  # noqa: F401
from lerobot.robots.so101_follower import SO101FollowerConfig  # noqa: F401
from lerobot.robots.so102_follower import SO102FollowerConfig  # noqa: F401
from lerobot.robots.koch_follower import KochFollowerConfig  # noqa: F401
from lerobot.scripts.server.constants import DEFAULT_FPS
from lerobot.scripts.server.helpers import (
    FPSTracker,
    RawObservation,
    TimedAction,
    get_logger,
    visualize_action_queue_size,
)

# LingBot-VLA imports
from image_tools import convert_to_uint8
from websocket_client_policy import WebsocketClientPolicy


# Aggregate function registry (same as LeRobot)
AGGREGATE_FUNCTIONS = {
    "weighted_average": lambda old, new: 0.3 * old + 0.7 * new,
    "latest_only": lambda old, new: new,
    "average": lambda old, new: 0.5 * old + 0.5 * new,
    "conservative": lambda old, new: 0.7 * old + 0.3 * new,
}


def get_aggregate_function(name: str) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    if name not in AGGREGATE_FUNCTIONS:
        available = list(AGGREGATE_FUNCTIONS.keys())
        raise ValueError(f"Unknown aggregate function '{name}'. Available: {available}")
    return AGGREGATE_FUNCTIONS[name]


class InferenceLatencyTracker:
    """滑动窗口推理延迟追踪器，用于 RTC 自适应提前触发."""

    def __init__(self, window_size: int = 5, init_latency_ms: float = 100.0):
        self.window_size = window_size
        self._history: list[float] = [init_latency_ms]
        self._lock = threading.Lock()

    def update(self, latency_ms: float):
        with self._lock:
            self._history.append(latency_ms)
            if len(self._history) > self.window_size:
                self._history.pop(0)

    @property
    def avg_latency_ms(self) -> float:
        with self._lock:
            return sum(self._history) / len(self._history)

    def estimate_inference_steps(self, control_dt_ms: float) -> float:
        """估算本次推理会消耗多少个控制步长."""
        return self.avg_latency_ms / max(control_dt_ms, 1e-6)


@dataclass
class LingBotVLARobotClientConfig:
    """Configuration for LingBotVLARobotClient.

    大部分参数与 LeRobot 的 RobotClientConfig 保持一致，增加了 LingBot-VLA 特有配置。
    """

    robot: RobotConfig = field(metadata={"help": "Robot configuration"})
    task: str = field(default="", metadata={"help": "Task instruction for the robot (e.g. 'Pick up the red cube')"})

    # WebSocket server configuration
    server_host: str = field(default="localhost", metadata={"help": "WebSocket server host. Can include protocol prefix like wss://host"})
    server_port: int = field(default=8006, metadata={"help": "WebSocket server port"})
    server_path: str = field(default="", metadata={"help": "WebSocket endpoint path, e.g. 'ws' or 'infer'"})
    use_ssl: bool = field(default=False, metadata={"help": "Use wss:// instead of ws://"})

    # LingBot-VLA specific configuration
    robot_config_name: str = field(
        default="robotwin",
        metadata={"help": "Name of robot config in configs/robot_configs/<name>.yaml"},
    )
    actions_per_chunk: int = field(
        default=25,
        metadata={"help": "Number of actions to use per chunk (LingBot-VLA's --use_length)"},
    )

    # Control behavior configuration
    fps: int = field(default=DEFAULT_FPS, metadata={"help": "Control frequency (Hz)"})
    chunk_size_threshold: float = field(
        default=0.5,
        metadata={"help": "Threshold for chunk size control. When queue_size/chunk_size > threshold, stop sending new observations."},
    )
    aggregate_fn_name: str = field(
        default="latest_only",
        metadata={"help": f"Action aggregation function when overlapping chunks are received. Options: {list(AGGREGATE_FUNCTIONS.keys())}"},
    )

    # Action mapping configuration
    action_output_keys: list[str] = field(
        default_factory=list,
        metadata={"help": "Order of LingBot-VLA action keys to concatenate into a flat action vector. "
                          "If empty, auto-detects all 2D array keys from inference output. "
                          "Example: ['action.arm.position', 'action.gripper.position']"},
    )

    # Real-Time Chunking (RTC) configuration
    rtc_enabled: bool = field(
        default=True,
        metadata={"help": "Enable Real-Time Chunking (RTC) for smoother robot motion. "
                          "When enabled, uses adaptive lookahead and progressive blending."},
    )
    rtc_lookahead_ratio: float = field(
        default=0.4,
        metadata={"help": "RTC: trigger next inference when remaining actions / chunk_size <= this ratio. "
                          "Lower = earlier trigger = more safety margin against inference jitter. "
                          "Only used when rtc_enabled=True. Range: [0, 1]"},
    )
    rtc_blend_steps: int = field(
        default=5,
        metadata={"help": "RTC: number of overlapping steps to perform progressive linear blending "
                          "when a new chunk arrives. 0 = disable blending."},
    )
    rtc_action_ema_alpha: float = field(
        default=0.3,
        metadata={"help": "RTC: EMA smoothing factor for executed actions (0=heavy smooth, 1=no smooth). "
                          "Helps suppress high-frequency jitter at execution layer."},
    )
    rtc_safety_margin_steps: int = field(
        default=2,
        metadata={"help": "RTC: extra safety margin in control steps when calculating adaptive trigger point."},
    )
    rtc_latency_window: int = field(
        default=5,
        metadata={"help": "RTC: sliding window size for inference latency moving average."},
    )

    # Debug configuration
    debug_visualize_queue_size: bool = field(
        default=False, metadata={"help": "Visualize action queue size after stopping"}
    )

    @property
    def environment_dt(self) -> float:
        return 1 / self.fps

    def __post_init__(self):
        if self.fps <= 0:
            raise ValueError(f"fps must be positive, got {self.fps}")
        if self.chunk_size_threshold < 0 or self.chunk_size_threshold > 1:
            raise ValueError(f"chunk_size_threshold must be between 0 and 1, got {self.chunk_size_threshold}")
        if self.actions_per_chunk <= 0:
            raise ValueError(f"actions_per_chunk must be positive, got {self.actions_per_chunk}")
        self.aggregate_fn = get_aggregate_function(self.aggregate_fn_name)

        # Validate RTC params
        if self.rtc_lookahead_ratio < 0 or self.rtc_lookahead_ratio > 1:
            raise ValueError(f"rtc_lookahead_ratio must be in [0, 1], got {self.rtc_lookahead_ratio}")
        if self.rtc_blend_steps < 0:
            raise ValueError(f"rtc_blend_steps must be >= 0, got {self.rtc_blend_steps}")
        if not (0.0 <= self.rtc_action_ema_alpha <= 1.0):
            raise ValueError(f"rtc_action_ema_alpha must be in [0, 1], got {self.rtc_action_ema_alpha}")


class LingBotVLARobotClient:
    """Robot client that connects to a LingBot-VLA WebSocket inference server.

    Architecture (same as LeRobot robot_client):
    - Main thread (control_loop): reads robot observations, sends them to inference thread,
      and executes actions from the action queue.
    - Background thread (receive_actions): consumes observations from obs_queue, calls
      LingBot-VLA inference via WebSocket, and fills the action queue with timed actions.
    """

    prefix = "lingbot_vla_robot_client"
    logger = get_logger(prefix)

    def __init__(self, config: LingBotVLARobotClientConfig):
        self.config = config

        # Initialize robot (LeRobot)
        self.robot = make_robot_from_config(config.robot)
        self.robot.connect()

        # Initialize WebSocket client (LingBot-VLA)
        self.logger.info(f"Connecting to LingBot-VLA server at ws://{config.server_host}:{config.server_port}")
        self.policy = WebsocketClientPolicy(
            host=config.server_host,
            port=config.server_port,
            path=config.server_path,
            use_ssl=config.use_ssl,
        )

        # Initialize robot config on the inference server side
        # This loads configs/robot_configs/<robot_config_name>.yaml and sets up FeatureTransform
        self.policy.reset(robo_name=config.robot_config_name)
        self.logger.info(f"Robot config '{config.robot_config_name}' initialized on inference server")

        self.shutdown_event = threading.Event()

        # Action queue (same design as LeRobot)
        self.latest_action_lock = threading.Lock()
        self.latest_action = -1
        self.action_chunk_size = config.actions_per_chunk

        self.action_queue = Queue()
        self.action_queue_lock = threading.Lock()
        self.action_queue_size = []

        self._chunk_size_threshold = config.chunk_size_threshold

        # Observation queue for async inference (maxsize=1 to always use latest observation)
        self.obs_queue: Queue[tuple[dict, int]] = Queue(maxsize=1)

        self.start_barrier = threading.Barrier(2)  # 2 threads: action receiver, control loop

        # FPS measurement
        self.fps_tracker = FPSTracker(target_fps=self.config.fps)

        # RTC: inference latency tracker for adaptive lookahead
        self.latency_tracker = InferenceLatencyTracker(
            window_size=config.rtc_latency_window,
            init_latency_ms=100.0,  # 默认假设 100ms 初始延迟
        )

        # RTC: action EMA smoothing state
        self._ema_action_lock = threading.Lock()
        self._ema_prev_action: torch.Tensor | None = None

        if config.rtc_enabled:
            self.logger.info(
                f"RTC enabled | lookahead_ratio={config.rtc_lookahead_ratio} | "
                f"blend_steps={config.rtc_blend_steps} | ema_alpha={config.rtc_action_ema_alpha} | "
                f"safety_margin={config.rtc_safety_margin_steps} | latency_window={config.rtc_latency_window}"
            )
        else:
            self.logger.info("RTC disabled, using legacy fixed-threshold mode")

        self.logger.info("Robot connected and LingBot-VLA policy ready")

    @property
    def running(self):
        return not self.shutdown_event.is_set()

    def start(self):
        """Start the robot client."""
        try:
            self.shutdown_event.clear()
            self.logger.info("LingBot-VLA RobotClient started")
            return True
        except Exception as e:
            self.logger.error(f"Failed to start client: {e}")
            return False

    def stop(self):
        """Stop the robot client and disconnect."""
        self.shutdown_event.set()
        self.robot.disconnect()
        self.logger.debug("Robot disconnected")
        self.logger.info("Client stopped")

    def _build_lingbot_observation(self, raw_observation: RawObservation, task: str) -> dict:
        """Convert LeRobot RawObservation to LingBot-VLA observation format.

        LingBot-VLA expects:
        - images: dict of {camera_name: np.uint8 HWC image}
        - state: np.float32 1D array (concatenated motor positions in feature order)
        - task: string
        """
        lingbot_obs = {}
        state_parts = []

        # Use robot's observation_features to distinguish images from state
        # and preserve the correct ordering for state concatenation.
        obs_features = self.robot.observation_features

        for key in obs_features:
            if key not in raw_observation:
                self.logger.warning(f"Missing observation key: {key}")
                continue

            value = raw_observation[key]

            # Camera features are tuples like (H, W, 3)
            if isinstance(obs_features[key], tuple):
                if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-1] == 3:
                    lingbot_obs[key] = convert_to_uint8(value)
                elif isinstance(value, torch.Tensor) and value.ndim == 3 and value.shape[0] == 3:
                    img = value.cpu()
                    if img.dtype == torch.float32:
                        img = (img * 255).clamp(0, 255)
                    img = img.byte().permute(1, 2, 0).numpy()
                    lingbot_obs[key] = img
                else:
                    lingbot_obs[key] = value
            else:
                # State / motor features
                if isinstance(value, torch.Tensor):
                    value = value.cpu().numpy()
                elif not isinstance(value, np.ndarray):
                    value = np.array([value], dtype=np.float32)

                if value.ndim == 0:
                    value = value.reshape(1)
                state_parts.append(value.astype(np.float32).flatten())

        if state_parts:
            lingbot_obs["observation.state"] = np.concatenate(state_parts).astype(np.float32)

        lingbot_obs["task"] = task if task else ""

        return lingbot_obs

    def _lingbot_action_to_timed_actions(
        self, lingbot_action: dict[str, Any], start_timestep: int
    ) -> list[TimedAction]:
        """Convert LingBot-VLA action dict to list of LeRobot TimedAction.

        LingBot-VLA returns action chunks like:
        {
            "action.arm.position": np.ndarray (actions_per_chunk, 12),
            "action.effector.position": np.ndarray (actions_per_chunk, 2),
            "server_timing": {...},  # metadata, ignore
        }

        We reassemble the action into the correct motor order for the robot:
        [left_arm_6dof, left_gripper, right_arm_6dof, right_gripper].
        """
        # Filter out metadata keys
        candidate_keys = [k for k in lingbot_action.keys() if isinstance(lingbot_action[k], np.ndarray)]
        action_keys = [k for k in candidate_keys if lingbot_action[k].ndim == 2]

        if not action_keys:
            self.logger.warning("No valid action chunk found in LingBot-VLA output")
            return []

        # Special handling for bi-manual robots: reassemble arm + effector into correct order
        if "action.arm.position" in action_keys and "action.effector.position" in action_keys:
            arm = lingbot_action["action.arm.position"]          # (chunk_len, 12)
            effector = lingbot_action["action.effector.position"]  # (chunk_len, 2)
            chunk_len = arm.shape[0]

            # Log reassembled action chunk stats
            reassembled = np.concatenate([
                arm[:, 0:6],
                effector[:, 0:1],
                arm[:, 6:12],
                effector[:, 1:2],
            ], axis=1)
            self.logger.info(
                f"[Reassemble] action.arm.position + action.effector.position -> "
                f"shape={reassembled.shape} | "
                f"mean={np.mean(reassembled, axis=0).round(4).tolist()} | "
                f"std={np.std(reassembled, axis=0).round(4).tolist()} | "
                f"min={np.min(reassembled, axis=0).round(4).tolist()} | "
                f"max={np.max(reassembled, axis=0).round(4).tolist()}"
            )

            timed_actions = []
            for t in range(min(chunk_len, self.config.actions_per_chunk)):
                # Reassemble: [left_arm_joints(6), left_gripper(1), right_arm_joints(6), right_gripper(1)]
                action_vector = torch.from_numpy(np.concatenate([
                    arm[t, 0:6],
                    effector[t, 0:1],
                    arm[t, 6:12],
                    effector[t, 1:2],
                ])).float()
                timed_actions.append(
                    TimedAction(
                        timestamp=time.time(),
                        timestep=start_timestep + t,
                        action=action_vector,
                    )
                )
            return timed_actions

        # Generic fallback for other robot types (handles flat 'action' key from server)
        ordered_keys = self.config.action_output_keys if self.config.action_output_keys else sorted(action_keys)

        for key in ordered_keys:
            if key not in lingbot_action:
                raise ValueError(
                    f"Configured action key '{key}' not found in LingBot-VLA output. "
                    f"Available keys: {list(lingbot_action.keys())}. "
                    f"Please set --action_output_keys correctly."
                )

        chunk_len = lingbot_action[ordered_keys[0]].shape[0]

        expected_dim = sum(lingbot_action[k].shape[1] for k in ordered_keys)
        robot_action_dim = len(self.robot.action_features)
        if expected_dim != robot_action_dim:
            self.logger.warning(
                f"Action dimension mismatch: LingBot-VLA output dim={expected_dim} "
                f"(keys={ordered_keys}), robot expects dim={robot_action_dim}. "
                f"You may need to adjust --action_output_keys or override "
                f"'_lingbot_action_to_timed_actions'."
            )

        timed_actions = []
        for t in range(min(chunk_len, self.config.actions_per_chunk)):
            action_parts = []
            for key in ordered_keys:
                action_t = lingbot_action[key][t]
                if isinstance(action_t, torch.Tensor):
                    action_t = action_t.cpu().numpy()
                action_parts.append(np.atleast_1d(action_t))

            action_vector = torch.from_numpy(np.concatenate(action_parts)).float()
            timed_actions.append(
                TimedAction(
                    timestamp=time.time(),
                    timestep=start_timestep + t,
                    action=action_vector,
                )
            )

        return timed_actions

    def _aggregate_action_queues(
        self,
        incoming_actions: list[TimedAction],
        aggregate_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ):
        """Merge incoming actions into the local action queue, aggregating overlapping timesteps.

        Same logic as LeRobot's robot_client._aggregate_action_queues.
        When RTC is enabled and blend_steps > 0, uses progressive linear blending
        instead of plain aggregation in the overlap region.
        """
        if aggregate_fn is None:
            def aggregate_fn(x1, x2):
                return x2

        # --- RTC: progressive blending setup ---
        use_blending = self.config.rtc_enabled and self.config.rtc_blend_steps > 0
        blend_steps = self.config.rtc_blend_steps if use_blending else 0

        future_action_queue = Queue()
        with self.action_queue_lock:
            internal_queue = list(self.action_queue.queue)

        current_action_queue = {action.get_timestep(): action.get_action() for action in internal_queue}

        # Determine overlap region for blending
        if use_blending and current_action_queue and incoming_actions:
            existing_timesteps = sorted(current_action_queue.keys())
            incoming_timesteps = sorted({a.get_timestep() for a in incoming_actions})
            overlap = [t for t in incoming_timesteps if t in current_action_queue]
            # Only blend the last `blend_steps` of the overlap
            blend_region = set(overlap[-blend_steps:]) if len(overlap) > 0 else set()
        else:
            blend_region = set()

        # Build a helper to compute blend alpha for a timestep in the overlap region.
        # alpha = (idx + 1) / (L + 1): new action weight increases linearly.
        if blend_region:
            sorted_blend_ts = sorted(blend_region)

        def _blend_alpha(ts: int) -> float:
            if ts not in blend_region:
                return 1.0  # no blending, use new action fully
            idx = sorted_blend_ts.index(ts)
            return (idx + 1) / (len(sorted_blend_ts) + 1)

        # Collect incoming timesteps for quick lookup
        incoming_ts_set = {a.get_timestep() for a in incoming_actions}

        # First, add all new/updated actions from the incoming chunk
        for new_action in incoming_actions:
            with self.latest_action_lock:
                latest_action = self.latest_action

            # Skip actions older than the latest executed action
            if new_action.get_timestep() <= latest_action:
                continue

            ts = new_action.get_timestep()

            # New timestep: add directly
            if ts not in current_action_queue:
                future_action_queue.put(new_action)
                continue

            # Existing timestep: aggregate (with optional progressive blending)
            old_action = current_action_queue[ts]
            new_raw_action = new_action.get_action()

            if use_blending and ts in blend_region:
                alpha = _blend_alpha(ts)
                blended = (1 - alpha) * old_action + alpha * new_raw_action
                final_action = blended
            else:
                final_action = aggregate_fn(old_action, new_raw_action)

            future_action_queue.put(
                TimedAction(
                    timestamp=new_action.get_timestamp(),
                    timestep=ts,
                    action=final_action,
                )
            )

        # RTC safety: preserve old actions that are not covered by the incoming chunk
        # and are still in the future. This prevents gaps if server returns a shorter chunk.
        for old_action in internal_queue:
            ts = old_action.get_timestep()
            with self.latest_action_lock:
                if ts <= self.latest_action:
                    continue
            if ts not in incoming_ts_set:
                future_action_queue.put(old_action)

        with self.action_queue_lock:
            self.action_queue = future_action_queue

    def receive_actions(self, verbose: bool = False):
        """Background thread: consume observations from obs_queue, infer, fill action_queue."""
        self.start_barrier.wait()
        self.logger.info("Action receiver thread starting")

        while self.running:
            try:
                lingbot_obs, start_timestep = self.obs_queue.get(timeout=0.1)
            except Empty:
                continue

            infer_start = time.perf_counter()
            try:
                action_chunk = self.policy.infer(lingbot_obs)
            except Exception as e:
                self.logger.error(f"Inference error: {e}")
                continue
            infer_time = time.perf_counter() - infer_start
            infer_time_ms = infer_time * 1000.0

            # RTC: track inference latency for adaptive lookahead
            self.latency_tracker.update(infer_time_ms)

            try:
                timed_actions = self._lingbot_action_to_timed_actions(action_chunk, start_timestep)
            except Exception as e:
                self.logger.error(f"Action conversion error: {e}")
                continue

            if len(timed_actions) > 0:
                self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))

                if verbose:
                    incoming_timesteps = [a.get_timestep() for a in timed_actions]
                    avg_lat = self.latency_tracker.avg_latency_ms
                    self.logger.info(
                        f"Inferred action chunk for step #{incoming_timesteps[0]} | "
                        f"Steps: {incoming_timesteps[0]}:{incoming_timesteps[-1]} | "
                        f"Inference time: {infer_time_ms:.2f}ms | "
                        f"Avg latency: {avg_lat:.2f}ms"
                    )

                self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)

            if verbose:
                with self.action_queue_lock:
                    current_queue_size = self.action_queue.qsize()
                self.logger.debug(f"Action queue size after inference: {current_queue_size}")

    def actions_available(self):
        with self.action_queue_lock:
            return not self.action_queue.empty()

    def _action_tensor_to_action_dict(self, action_tensor: torch.Tensor) -> dict[str, float]:
        action = {key: action_tensor[i].item() for i, key in enumerate(self.robot.action_features)}
        return action

    def control_loop_action(self, verbose: bool = False) -> dict[str, Any]:
        """Pop one action from the queue and send it to the robot.

        RTC: 可选对执行动作做 EMA 低通滤波，抑制高频抖动。
        """
        get_start = time.perf_counter()
        with self.action_queue_lock:
            self.action_queue_size.append(self.action_queue.qsize())
            timed_action = self.action_queue.get_nowait()
        get_end = time.perf_counter() - get_start

        raw_action_tensor = timed_action.get_action()

        # RTC: EMA smoothing at execution layer
        if self.config.rtc_enabled and self.config.rtc_action_ema_alpha < 1.0:
            with self._ema_action_lock:
                if self._ema_prev_action is None:
                    smoothed_action_tensor = raw_action_tensor
                else:
                    alpha = self.config.rtc_action_ema_alpha
                    smoothed_action_tensor = alpha * raw_action_tensor + (1 - alpha) * self._ema_prev_action
                self._ema_prev_action = smoothed_action_tensor.clone()
        else:
            smoothed_action_tensor = raw_action_tensor

        action = self._action_tensor_to_action_dict(smoothed_action_tensor)
        _performed_action = self.robot.send_action(action)

        with self.latest_action_lock:
            self.latest_action = timed_action.get_timestep()

        if verbose:
            with self.action_queue_lock:
                current_queue_size = self.action_queue.qsize()
            self.logger.debug(
                f"Ts={timed_action.get_timestamp()} | "
                f"Action #{timed_action.get_timestep()} performed | "
                f"Queue size: {current_queue_size}"
            )
            self.logger.debug(
                f"Popping action from queue took {get_end:.6f}s | Queue size: {current_queue_size}"
            )

        return _performed_action

    def _ready_to_send_observation(self):
        """Check if the client should send a new observation.

        RTC 自适应触发逻辑：
        - 当 rtc_enabled=True 时，根据历史推理延迟动态计算触发点。
          目标是在旧 chunk 刚好用完前，新 chunk 能及时到达。
        - 当 rtc_enabled=False 时，回退到固定 threshold 逻辑。
        """
        with self.action_queue_lock:
            queue_size = self.action_queue.qsize()

        if self.action_chunk_size <= 0:
            return True

        if self.config.rtc_enabled:
            # 自适应：估算推理会消耗多少控制步
            control_dt_ms = self.config.environment_dt * 1000.0
            est_steps = self.latency_tracker.estimate_inference_steps(control_dt_ms)
            # 触发点 = chunk_size - 预估消耗步数 - 安全余量
            trigger_point = max(
                1,
                int(self.action_chunk_size - est_steps - self.config.rtc_safety_margin_steps)
            )
            # 同时受 lookahead_ratio 保护（不晚于该比例触发）
            max_trigger = max(1, int(self.action_chunk_size * self.config.rtc_lookahead_ratio))
            trigger_point = min(trigger_point, max_trigger)
            return queue_size <= trigger_point
        else:
            return queue_size / self.action_chunk_size <= self._chunk_size_threshold

    def control_loop_observation(self, task: str, verbose: bool = False) -> RawObservation | None:
        """Capture robot observation, convert to LingBot-VLA format, and push to obs_queue."""
        try:
            start_time = time.perf_counter()

            raw_observation: RawObservation = self.robot.get_observation()
            raw_observation["task"] = task

            lingbot_obs = self._build_lingbot_observation(raw_observation, task)
            with self.latest_action_lock:
                latest_action = self.latest_action

            # Put into obs_queue, replacing old observation if full (always use latest)
            next_timestep = max(latest_action + 1, 0)
            try:
                self.obs_queue.put_nowait((lingbot_obs, next_timestep))
            except Full:
                try:
                    self.obs_queue.get_nowait()
                    self.obs_queue.put_nowait((lingbot_obs, next_timestep))
                except Empty:
                    pass

            obs_capture_time = time.perf_counter() - start_time

            if verbose:
                fps_metrics = self.fps_tracker.calculate_fps_metrics(time.time())
                self.logger.info(
                    f"Obs captured | Avg FPS: {fps_metrics['avg_fps']:.2f} | "
                    f"Target: {fps_metrics['target_fps']:.2f}"
                )
                self.logger.debug(f"Capturing observation took {obs_capture_time:.6f}s")

            return raw_observation

        except Exception as e:
            self.logger.error(f"Error in observation sender: {e}")
            return None

    def control_loop(self, task: str, verbose: bool = False):
        """Main control loop: execute actions and stream observations.

        Runs in the main thread. Uses two threads total:
        - Main thread: this loop (execute actions + push observations)
        - Background thread: receive_actions (consume obs + infer + push actions)
        """
        self.start_barrier.wait()
        self.logger.info("Control loop thread starting")

        _performed_action = None
        _captured_observation = None

        while self.running:
            control_loop_start = time.perf_counter()

            # (1) Perform action if available
            if self.actions_available():
                _performed_action = self.control_loop_action(verbose)

            # (2) Send observation to inference thread if queue is not too full
            if self._ready_to_send_observation():
                _captured_observation = self.control_loop_observation(task, verbose)

            elapsed = time.perf_counter() - control_loop_start
            # self.logger.info(f"Control loop (ms): {elapsed * 1000:.2f}")

            # Dynamically adjust sleep to maintain control frequency
            time.sleep(max(0, self.config.environment_dt - elapsed))

        return _captured_observation, _performed_action


@draccus.wrap()
def main(cfg: LingBotVLARobotClientConfig):
    logging.info(pformat(asdict(cfg)))

    client = LingBotVLARobotClient(cfg)

    if client.start():
        client.logger.info("Starting action receiver thread...")

        # Create and start action receiver thread
        action_receiver_thread = threading.Thread(
            target=client.receive_actions, daemon=True, kwargs={"verbose": True}
        )
        action_receiver_thread.start()

        try:
            # Main thread runs the control loop
            client.control_loop(task=cfg.task, verbose=True)
        finally:
            client.stop()
            action_receiver_thread.join()
            if cfg.debug_visualize_queue_size:
                visualize_action_queue_size(client.action_queue_size)
            client.logger.info("Client stopped")


if __name__ == "__main__":
    main()

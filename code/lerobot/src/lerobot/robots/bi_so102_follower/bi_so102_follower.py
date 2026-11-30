#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import time
from functools import cached_property
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.motors import Motor, MotorNormMode
from lerobot.robots.so102_follower import SO102Follower
from lerobot.robots.so102_follower.config_so102_follower import SO102FollowerConfig

from ..robot import Robot
from .config_bi_so102_follower import BiSO102FollowerConfig

from lerobot.model.SO101Robot import SO101Kinematics

logger = logging.getLogger(__name__)


class BiSO102Follower(Robot):
    """
    [Bimanual SO-102 Follower Arms](https://github.com/TheRobotStudio/SO-ARM100) designed by TheRobotStudio
    This bimanual robot uses SO-102 follower arms.
    """

    config_class = BiSO102FollowerConfig
    name = "bi_so102_follower"

    # Motors that live on the left arm bus but are exposed without a left_/right_ prefix.
    HEAD_MOTOR_NAMES: tuple[str, ...] = ("head_pitch", "head_yaw")

    def __init__(self, config: BiSO102FollowerConfig):
        super().__init__(config)
        self.config = config

        # Head servos share the left arm bus.
        head_norm_mode = MotorNormMode.DEGREES if config.head_use_degrees else MotorNormMode.RANGE_M100_100
        left_extra_motors = {}
        if config.head_pitch_id is not None:
            left_extra_motors["head_pitch"] = Motor(config.head_pitch_id, config.head_motor_model, head_norm_mode)
        if config.head_yaw_id is not None:
            left_extra_motors["head_yaw"] = Motor(config.head_yaw_id, config.head_motor_model, head_norm_mode)

        left_arm_config = SO102FollowerConfig(
            id=config.left_arm_id,
            calibration_dir=config.calibration_dir,
            port=config.left_arm_port,
            disable_torque_on_disconnect=config.left_arm_disable_torque_on_disconnect,
            max_relative_target=config.left_arm_max_relative_target,
            use_degrees=config.left_arm_use_degrees,
            cameras={},
        )

        right_arm_config = SO102FollowerConfig(
            id=config.right_arm_id,
            calibration_dir=config.calibration_dir,
            port=config.right_arm_port,
            disable_torque_on_disconnect=config.right_arm_disable_torque_on_disconnect,
            max_relative_target=config.right_arm_max_relative_target,
            use_degrees=config.right_arm_use_degrees,
            cameras={},
        )

        self.left_arm = SO102Follower(left_arm_config, extra_motors=left_extra_motors or None)
        self.right_arm = SO102Follower(right_arm_config)
        self.cameras = make_cameras_from_configs(config.cameras)

    @property
    def _motors_ft(self) -> dict[str, type]:
        # Head motors are intentionally excluded from observations/actions.
        left_body = {
            f"left_{motor}.pos": float
            for motor in self.left_arm.bus.motors
            if motor not in self.HEAD_MOTOR_NAMES
        }
        right_body = {f"right_{motor}.pos": float for motor in self.right_arm.bus.motors}
        return left_body | right_body

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3) for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    @property
    def is_connected(self) -> bool:
        return (
            self.left_arm.bus.is_connected
            and self.right_arm.bus.is_connected
            and all(cam.is_connected for cam in self.cameras.values())
        )

    def connect(self, calibrate: bool = True) -> None:
        self.left_arm.connect(calibrate)
        self.right_arm.connect(calibrate)

        for cam in self.cameras.values():
            cam.connect()

        self._initialize_head_position()

    def _initialize_head_position(self) -> None:
        """Move the head servos to their configured initial angle.

        Head servos are excluded from observations/actions; they are only used to
        position the top camera and are initialized once at connection time.
        """
        head_goals = {}
        for motor_name, init_deg in (
            ("head_pitch", self.config.head_pitch_init_deg),
            ("head_yaw", self.config.head_yaw_init_deg),
        ):
            if motor_name not in self.left_arm.bus.motors:
                continue

            motor = self.left_arm.bus.motors[motor_name]
            if motor.norm_mode is MotorNormMode.DEGREES:
                goal = init_deg
            elif motor.norm_mode is MotorNormMode.RANGE_M100_100:
                # Map [-180, 180] degrees to [-100, 100].
                goal = max(-100.0, min(100.0, init_deg / 180.0 * 100.0))
            else:
                logger.warning(f"Unsupported norm mode {motor.norm_mode} for {motor_name}, skipping init.")
                continue

            head_goals[motor_name] = goal

        if head_goals:
            logger.info(f"Initializing head servos to {head_goals}")
            self.left_arm.bus.sync_write("Goal_Position", head_goals)

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    def calibrate(self) -> None:
        self.left_arm.calibrate()
        self.right_arm.calibrate()

    def configure(self) -> None:
        self.left_arm.configure()
        self.right_arm.configure()

    def setup_motors(self) -> None:
        self.left_arm.setup_motors()
        self.right_arm.setup_motors()

    def get_observation(self) -> dict[str, Any]:
        obs_dict = {}

        # Add "left_" prefix
        left_obs = self.left_arm.get_observation()
        obs_dict.update({f"left_{key}": value for key, value in left_obs.items()})

        # Add "right_" prefix
        right_obs = self.right_arm.get_observation()
        obs_dict.update({f"right_{key}": value for key, value in right_obs.items()})

        for cam_key, cam in self.cameras.items():
            start = time.perf_counter()
            obs_dict[cam_key] = cam.async_read()
            dt_ms = (time.perf_counter() - start) * 1e3
            logger.debug(f"{self} read {cam_key}: {dt_ms:.1f}ms")

        return obs_dict

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        # Remove "left_" prefix
        left_action = {
            key.removeprefix("left_"): value for key, value in action.items() if key.startswith("left_")
        }
        # Remove "right_" prefix
        right_action = {
            key.removeprefix("right_"): value for key, value in action.items() if key.startswith("right_")
        }

        send_action_left = self.left_arm.send_action(left_action)
        send_action_right = self.right_arm.send_action(right_action)

        # Add prefixes back
        prefixed_send_action_left = {f"left_{key}": value for key, value in send_action_left.items()}
        prefixed_send_action_right = {f"right_{key}": value for key, value in send_action_right.items()}

        return {**prefixed_send_action_left, **prefixed_send_action_right}

    def disconnect(self):
        self.left_arm.disconnect()
        self.right_arm.disconnect()

        for cam in self.cameras.values():
            cam.disconnect()

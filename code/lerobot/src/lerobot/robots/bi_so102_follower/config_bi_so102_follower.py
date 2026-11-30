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

from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ..config import RobotConfig


@RobotConfig.register_subclass("bi_so102_follower")
@dataclass
class BiSO102FollowerConfig(RobotConfig):
    left_arm_port: str
    right_arm_port: str
    left_arm_id: str = None
    right_arm_id: str = None

    # Optional
    left_arm_disable_torque_on_disconnect: bool = True
    left_arm_max_relative_target: int | None = None
    left_arm_use_degrees: bool = False
    right_arm_disable_torque_on_disconnect: bool = True
    right_arm_max_relative_target: int | None = None
    right_arm_use_degrees: bool = False

    # Head servos share the same bus as the left arm.
    # They are used only to position the top camera and are NOT part of
    # recorded observations/actions.
    head_pitch_id: int | None = None
    head_yaw_id: int | None = None
    head_motor_model: str = "sts3215"
    head_use_degrees: bool = False
    head_pitch_init_deg: float = 0.0
    head_yaw_init_deg: float = 0.0

    # cameras (shared between both arms)
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

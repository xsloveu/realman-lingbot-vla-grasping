# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
Simple script to control a robot from teleoperation.

Example:

```shell
python -m lerobot.teleoperate \
    --robot.type=so101_follower \
    --robot.port=/dev/tty.usbmodem58760431541 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
    --robot.id=black \
    --teleop.type=so101_leader \
    --teleop.port=/dev/tty.usbmodem58760431551 \
    --teleop.id=blue \
    --display_data=true
```

Example teleoperation with bimanual so100:

```shell
python -m lerobot.teleoperate \
  --robot.type=bi_so100_follower \
  --robot.left_arm_port=/dev/tty.usbmodem5A460851411 \
  --robot.right_arm_port=/dev/tty.usbmodem5A460812391 \
  --robot.id=bimanual_follower \
  --robot.cameras='{
    left: {"type": "opencv", "index_or_path": 0, "width": 1920, "height": 1080, "fps": 30},
    top: {"type": "opencv", "index_or_path": 1, "width": 1920, "height": 1080, "fps": 30},
    right: {"type": "opencv", "index_or_path": 2, "width": 1920, "height": 1080, "fps": 30}
  }' \
  --teleop.type=bi_so100_leader \
  --teleop.left_arm_port=/dev/tty.usbmodem5A460828611 \
  --teleop.right_arm_port=/dev/tty.usbmodem5A460826981 \
  --teleop.id=bimanual_leader \
  --display_data=true
```

"""

import logging
import time
from dataclasses import asdict, dataclass
from pprint import pformat

import draccus
import rerun as rr

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense.configuration_realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    bi_so100_follower,
    bi_so101_follower,
    bi_so102_follower,
    hope_jr,
    koch_follower,
    make_robot_from_config,
    so100_follower,
    so101_follower,
    so102_follower
)
from lerobot.teleoperators import (  # noqa: F401
    Teleoperator,
    TeleoperatorConfig,
    bi_so100_leader,
    # bi_so101_leader,
    bi_so102_leader,
    gamepad,
    homunculus,
    koch_leader,
    make_teleoperator_from_config,
    so100_leader,
    so101_leader,
    so102_leader,
    bi_koch_leader
)
from lerobot.utils.robot_utils import busy_wait
from lerobot.utils.utils import init_logging, move_cursor_up
from lerobot.utils.visualization_utils import _init_rerun, log_rerun_data
from lerobot.utils.control_utils import init_keyboard_listener

@dataclass
class TeleoperateConfig:
    # TODO: pepijn, steven: if more robots require multiple teleoperators (like lekiwi) its good to make this possibele in teleop.py and record.py with List[Teleoperator]
    teleop: TeleoperatorConfig
    robot: RobotConfig
    # Limit the maximum frames per second.
    fps: int = 60
    teleop_time_s: float | None = None
    # Display all cameras on screen
    display_data: bool = False
    use_ee_control: bool = False


def teleop_loop(
    teleop: Teleoperator, robot: Robot, fps: int, display_data: bool = False, duration: float | None = None, use_ee_control: bool = False
):
    display_len = max(len(key) for key in robot.action_features)
    start = time.perf_counter()
    listener, events = init_keyboard_listener()
    if use_ee_control:
        logging.info("Using end-effector position control for teleoperation.")
    while True:
        if events["exit_early"]:
            events["exit_early"] = False
            break
        loop_start = time.perf_counter()
        action = teleop.get_action()
        target_action = action.copy()
        if display_data:
            observation = robot.get_observation()
            log_rerun_data(observation, action)

        # 如果使用异构的主从臂，则使用末端位置控制
        if use_ee_control:
            if isinstance(teleop, bi_koch_leader.BiKochLeader) and isinstance(robot, bi_so100_follower.BiSO100Follower):
                # 暂时只实现bi_koch_leader -> bi_so100_follower 的异构主从臂控制
                # 分别提取左、右主臂的action
                left_action = {k.replace("left_", ""): v for k, v in action.items() if "left_" in k}
                right_action = {k.replace("right_", ""): v for k, v in action.items() if "right_" in k}
                # 计算左、右主臂的末端位置并乘上缩放系数
                left_ee_pos = teleop.get_ee_pos(left_action)*1.2348656363815336   #TODO: 这里的缩放系数后续可以根据具体的臂型进行调整
                right_ee_pos = teleop.get_ee_pos(right_action)*1.2348656363815336
                # 计算左右末端位置对应的从臂大臂、小臂joint角度
                left_follower_joints = robot.kin.inverse_kinematics(left_ee_pos)
                right_follower_joints = robot.kin.inverse_kinematics(right_ee_pos)
                # 覆盖action中的大臂、小臂、手腕flex目标位置，其余关节保持不变
                action['left_shoulder_lift.pos'] = left_follower_joints[0]
                action['left_elbow_flex.pos'] = left_follower_joints[1]
                action['left_wrist_flex.pos'] -= left_follower_joints[0] + left_follower_joints[1]  # 保持手腕flex相对位置不变
                action['right_shoulder_lift.pos'] = right_follower_joints[0]
                action['right_elbow_flex.pos'] = right_follower_joints[1]
                action['right_wrist_flex.pos'] -= right_follower_joints[0] + right_follower_joints[1]  # 保持手腕flex相对位置不变
            elif isinstance(teleop, koch_leader.KochLeader) and isinstance(robot, so101_follower.SO101Follower):
                # koch_leader -> so101_follower 的异构主从臂控制
                ee_pos = teleop.get_ee_pose(action)
                x,y = ee_pos * 1.2348656363815336  # TODO: 这里的缩放系数后续可以根据具体的臂型进行调整
                y-=0.07
                follower_joints = robot.kin.inverse_kinematics(x,y)
                target_action['shoulder_pan.pos'] = -action['shoulder_pan.pos']  # pan方向相反
                target_action['shoulder_lift.pos'] = follower_joints[0]
                target_action['elbow_flex.pos'] = follower_joints[1]
                target_action['wrist_flex.pos'] = - (follower_joints[0] + follower_joints[1]) - (action['wrist_flex.pos'] - action['shoulder_lift.pos'] + action['elbow_flex.pos'])  # wrist_flex方向相反
                target_action['wrist_roll.pos'] = -action['wrist_roll.pos']  # wrist_roll方向相反

        robot.send_action(target_action)
        dt_s = time.perf_counter() - loop_start
        busy_wait(1 / fps - dt_s)

        loop_s = time.perf_counter() - loop_start

        print("\n" + "-" * (display_len + 10))
        print(f"{'NAME':<{display_len}} | {'NORM':>7}")
        for motor, value in action.items():
            print(f"{motor:<{display_len}} | {value:>7.2f}")
        print(f"\ntime: {loop_s * 1e3:.2f}ms ({1 / loop_s:.0f} Hz)")

        if duration is not None and time.perf_counter() - start >= duration:
            return

        move_cursor_up(len(action) + 5)


@draccus.wrap()
def teleoperate(cfg: TeleoperateConfig):
    init_logging()
    logging.info(pformat(asdict(cfg)))
    if cfg.display_data:
        _init_rerun(session_name="teleoperation")

    teleop = make_teleoperator_from_config(cfg.teleop)
    robot = make_robot_from_config(cfg.robot)

    teleop.connect()
    robot.connect()

    try:
        teleop_loop(teleop, robot, cfg.fps, display_data=cfg.display_data, duration=cfg.teleop_time_s, use_ee_control=cfg.use_ee_control if 'use_ee_control' in cfg.__dict__ else False)
    except KeyboardInterrupt:
        pass
    finally:
        if cfg.display_data:
            rr.rerun_shutdown()
        teleop.disconnect()
        robot.disconnect()


def main():
    teleoperate()


if __name__ == "__main__":
    main()

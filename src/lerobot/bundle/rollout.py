# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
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

r"""Run a bundle written by `lerobot-export` on a robot, without PyTorch: `lerobot-rollout --bundle.path`.

It reuses the robot and camera configs, the robot factory, the joint-order rule, the dispatch helpers, the
interpolator, the cycle timer, the status logs and the return to the starting pose of `lerobot-rollout`, and
loads none of the PyTorch packages. So it runs the base strategy only: recording, teleoperation, the planner,
RTC and remote inference need those packages, and stay with the PyTorch mode of `lerobot-rollout`.

```bash
lerobot-rollout \
    --bundle.path=outputs/export/act_executorch_tensorrt \
    --robot.type=so101_follower --robot.port=/dev/ttyACM0 \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --duration=30
```
"""

from __future__ import annotations

import argparse
import importlib
import logging
import math
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from threading import Event
from typing import cast

import draccus
import numpy as np

# Registers the robot and camera configs `--robot.type` and `--robot.cameras` choose from. The Unitree G1
# and the sim robot are not here: their configs import the simulation environments, which import PyTorch.
from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401
from lerobot.cameras.realsense import RealSenseCameraConfig  # noqa: F401
from lerobot.cameras.zmq import ZMQCameraConfig  # noqa: F401
from lerobot.robots import (  # noqa: F401
    Robot,
    RobotConfig,
    asimov,
    bi_metal_follower,
    bi_openarm_follower,
    bi_rebot_b601_follower,
    bi_so_follower,
    bi_yam_follower,
    earthrover_mini_plus,
    hope_jr,
    koch_follower,
    lekiwi,
    make_robot_from_config,
    metal_follower,
    omx_follower,
    openarm_follower,
    rebot_b601_follower,
    so_follower,
    yam_follower,
)
from lerobot.utils import init_logging, register_third_party_plugins
from lerobot.utils.action_dispatch import dispatch_tick
from lerobot.utils.action_interpolator import ActionInterpolator
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE
from lerobot.utils.cycle_timer import CycleTimer
from lerobot.utils.import_utils import PLUGIN_DISCOVERY_SUFFIX, filter_arg, parse_plugin_args
from lerobot.utils.process import ProcessSignalHandler
from lerobot.utils.robot_utils import policy_hw_features, return_to_position
from lerobot.utils.rollout_status import RolloutStatusReporter

from .engine import BundleEngine
from .manifest import Bundle, is_bundle

logger = logging.getLogger(__name__)


@dataclass
class BundleConfig:
    """The bundle to run."""

    # The folder `lerobot-export` wrote. A bundle on the Hub must be downloaded first, for example with
    # `hf download <repo> --local-dir <folder>`.
    path: Path


@dataclass
class BundleRolloutConfig:
    """`lerobot-rollout --bundle.path`. The fields mean what they mean for `lerobot-rollout`."""

    bundle: BundleConfig
    robot: RobotConfig
    # Actions of the bundle played per second.
    fps: float = 30.0
    # Run time in seconds; 0 runs until Ctrl-C.
    duration: float = 0.0
    # Robot commands sent per action of the bundle, interpolated in between.
    interpolation_multiplier: int = 1
    # The task, for a bundle that reads one. A bundle exported for a task, without task tokens, runs only it.
    task: str = ""
    # Renames the robot's observation keys to the names the bundle takes.
    rename_map: dict[str, str] = field(default_factory=dict)
    # Move the robot back to the joint positions it had when it connected, before disconnecting.
    return_to_initial_position: bool = True
    # Periodic health logs in seconds; 0 disables them.
    status_interval_s: float = 5.0

    def __post_init__(self) -> None:
        """Refuse settings that cannot run, before anything loads."""
        if not math.isfinite(self.status_interval_s) or self.status_interval_s < 0:
            raise ValueError("status_interval_s must be finite and >= 0")
        if not is_bundle(self.bundle.path):
            raise ValueError(
                f"{self.bundle.path} is not a bundle written by lerobot-export: it has no export.json. A "
                "bundle on the Hub must be downloaded first, for example with "
                "`hf download <repo> --local-dir <folder>`."
            )
        if not 0 < self.fps < float("inf"):
            raise ValueError(f"fps must be finite and > 0, got {self.fps}")
        if self.interpolation_multiplier < 1:
            raise ValueError(f"interpolation_multiplier must be >= 1, got {self.interpolation_multiplier}")


@dataclass(frozen=True)
class _RobotFrame:
    """Which robot values make up the bundle's frame, and which robot actions its actions are.

    The rule is the one `lerobot-rollout` uses for a PyTorch policy (see
    [`~lerobot.utils.robot_utils.policy_hw_features`]): the state holds the position and velocity channels, in
    the order of the bundle's action names when both hold the same joints, and each camera is one image.
    """

    state: list[str]
    cameras: dict[str, tuple[int, ...]]
    actions: list[str]

    @classmethod
    def of(cls, robot: Robot, action_names: list[str] | None) -> _RobotFrame:
        """The frame of `robot` for a bundle whose actions are named `action_names`, if it records them."""
        observation, action = policy_hw_features(robot, action_names)
        return cls(
            state=[name for name, feature in observation.items() if not isinstance(feature, tuple)],
            cameras={name: feature for name, feature in observation.items() if isinstance(feature, tuple)},
            actions=list(action),
        )

    def shapes(self) -> dict[str, tuple[int, ...]]:
        """The shape of each key of the frame."""
        shapes = {f"{OBS_IMAGES}.{name}": shape for name, shape in self.cameras.items()}
        if self.state:
            shapes[OBS_STATE] = (len(self.state),)
        return shapes

    def frame(self, observation: dict) -> dict[str, np.ndarray]:
        """The frame for one robot observation."""
        frame = {f"{OBS_IMAGES}.{name}": observation[name] for name in self.cameras}
        if self.state:
            frame[OBS_STATE] = np.array([observation[name] for name in self.state], dtype=np.float32)
        return frame

    def action(self, target: np.ndarray) -> dict[str, float]:
        """The robot action for one target of the bundle."""
        return dict(zip(self.actions, target.tolist(), strict=True))


def rollout(cfg: BundleRolloutConfig) -> None:
    """Check the bundle and the robot, then run the bundle on the robot until Ctrl-C or `cfg.duration`."""
    stop = cast(Event, ProcessSignalHandler(use_threads=True, display_pid=False).shutdown_event)
    bundle = Bundle.read(cfg.bundle.path)
    logger.info("Loading the bundle from '%s'...", bundle.path)
    engine = BundleEngine(bundle, task=cfg.task, rename_map=cfg.rename_map, stop_event=stop)
    engine.latency.configure(cfg.status_interval_s)
    status = RolloutStatusReporter(engine.latency, cfg.status_interval_s, device=None)
    robot = make_robot_from_config(cfg.robot)
    robot_frame = _RobotFrame.of(robot, bundle.manifest.action_names)
    engine.check_robot(robot_frame.shapes(), robot_frame.actions)
    interpolator = ActionInterpolator(multiplier=cfg.interpolation_multiplier)
    timer = CycleTimer(cfg.fps, interpolator.multiplier, records_data=False)

    def send(target: np.ndarray) -> None:
        robot.send_action(robot_frame.action(target))

    logger.info("Connecting robot (%s)...", robot.name)
    try:
        robot.connect()
        observation = robot.get_observation()
        engine.check_frame(robot_frame.frame(observation))
        initial_position = {key: value for key, value in observation.items() if key.endswith(".pos")}
        start = time.perf_counter()
        logger.info("Running the bundle on the robot")
        while not stop.is_set():
            timer.tick(new_cycle=interpolator.needs_new_action())
            status.report_if_due(timer)
            if cfg.duration > 0 and time.perf_counter() - start >= cfg.duration:
                logger.info("Duration limit reached (%.0fs)", cfg.duration)
                break
            with timer.section("observe"):
                observation = robot.get_observation()
            dispatch_tick(
                engine, interpolator, partial(robot_frame.frame, observation), send=send, timer=timer
            )
            timer.wait()
        # Only after a clean stop: after an error, the robot is not moved again.
        if cfg.return_to_initial_position and initial_position:
            logger.info("Returning robot to initial position before shutdown...")
            return_to_position(robot, initial_position)
    finally:
        timer.log_run_summary()
        # A connect that fails may have opened the robot already, or not at all.
        if robot.is_connected:
            logger.info("Disconnecting robot")
            robot.disconnect()


def main() -> None:
    """`lerobot-rollout --bundle.path`, with the arguments of the command."""
    init_logging()
    args = sys.argv[1:]
    discovered = parse_plugin_args(PLUGIN_DISCOVERY_SUFFIX, args)
    for arg, package in discovered.items():
        if not arg.startswith("robot."):
            raise ValueError(f"--{arg}: bundle mode loads robot and camera plugins only.")
        # Only the package, which registers the robot: its other modules, such as a kinematics processor, may
        # import PyTorch.
        importlib.import_module(package)
        args = filter_arg(arg, args)
    # Any plugin may import PyTorch; camera plugins load anyway, as camera types sit in the robot's config.
    robot_package = f"robot.{PLUGIN_DISCOVERY_SUFFIX}" in discovered
    robot_plugins = not robot_package and _robot_may_come_from_a_plugin(args)
    register_third_party_plugins(kinds=("robot", "camera") if robot_plugins else ("camera",))
    rollout(draccus.parse(BundleRolloutConfig, args=args))


def _robot_may_come_from_a_plugin(args: Sequence[str]) -> bool:
    """Whether `--robot.type` names a robot that no loaded package registers, or a `--config_path` file may."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--robot.type", dest="robot_type")
    parser.add_argument("--config_path")
    selected, _ = parser.parse_known_args(args)
    if selected.robot_type is None:
        return selected.config_path is not None
    return selected.robot_type not in RobotConfig.get_known_choices()

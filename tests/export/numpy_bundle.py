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

"""Bundles run by a NumPy runtime, and a mock robot that records what it is told, all without PyTorch.

The runtime is not ExecuTorch, so the tests that use it show that running a bundle assumes no particular
runtime. A bundle names this module in its `runtime_imports`, which registers the runtime.
"""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

from lerobot.bundle.manifest import (
    ACTION_TOKENIZER,
    DECODED_ACTIONS,
    EMBEDDINGS,
    GENERATED_TOKENS,
    KNOWN_TASKS,
    TASK_LENGTH,
    TEST_CASE,
    ActionTokens,
    Bundle,
    BundleManifest,
    ProgramFiles,
    ProgramRun,
    TaskTokens,
)
from lerobot.bundle.runtime import Runtime, register_runtime
from lerobot.robots import RobotConfig
from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE
from tests.mocks.mock_robot import MockRobot, MockRobotConfig

RUNTIME = "numpy"


class ScaleProgram:
    """The array the program file holds, times the input as NumPy broadcasts them if the program takes one."""

    def __init__(self, path: Path, data: Path | None = None):
        self._scale = np.load(path)

    def __call__(self, *inputs: np.ndarray) -> tuple[np.ndarray, ...]:
        return (inputs[0] * self._scale if inputs else self._scale,)

    def to_numpy(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(value)

    def place(self, index: int, value: np.ndarray) -> np.ndarray:
        return value


register_runtime(RUNTIME, Runtime(ScaleProgram))


def make_numpy_bundle(
    path: Path, n_motors: int = 3, action_names: list[str] | None = None, expected_offset: float = 0.0
) -> Path:
    """A bundle whose chunk is the state, then twice the state."""
    path.mkdir(parents=True)
    scale = np.array([[1.0], [2.0]], np.float32)
    np.save(path / "model.npy", scale)
    state = np.arange(1, n_motors + 1, dtype=np.float32)
    save_file({OBS_STATE: state, ACTION: state[None] * scale + expected_offset}, path / TEST_CASE)
    manifest = BundleManifest(
        backend="numpy",
        runtime=RUNTIME,
        runtime_imports=[__name__],
        programs={"model": ProgramFiles("model.npy")},
        runs=[ProgramRun("model", "model", [OBS_STATE], [ACTION])],
        action_names=action_names,
        action_scale=[1.0] * n_motors,
        tolerance=1e-6,
    )
    Bundle(path, manifest).write()
    return path


def make_token_bundle(
    path: Path, tokenizer: str, spec: ActionTokens, tokens: np.ndarray, actions: np.ndarray
) -> Path:
    """A bundle of a policy that writes its actions as tokens, whose test case expects `actions`.

    One program generates `tokens`, the bundle decodes them with the FAST tokenizer file `tokenizer` as `spec` says,
    and another program plays the decoded actions.
    """
    path.mkdir(parents=True)
    np.save(path / "tokens.npy", tokens)
    np.save(path / "actions.npy", np.ones(spec.action_dim, np.float32))
    (path / ACTION_TOKENIZER).write_text(tokenizer, encoding="utf-8")
    save_file({OBS_STATE: np.zeros(1, np.float32), ACTION: actions}, path / TEST_CASE)
    manifest = BundleManifest(
        backend="numpy",
        runtime=RUNTIME,
        runtime_imports=[__name__],
        programs={"tokens": ProgramFiles("tokens.npy"), "actions": ProgramFiles("actions.npy")},
        runs=[
            ProgramRun("tokens", "tokens", [], [GENERATED_TOKENS]),
            ProgramRun("actions", "actions", [DECODED_ACTIONS], [ACTION]),
        ],
        action_tokens=spec,
        action_scale=[1.0] * spec.action_dim,
        tolerance=1e-6,
    )
    Bundle(path, manifest).write()
    return path


def make_task_bundle(path: Path, known_tasks: dict[str, list[int]]) -> Path:
    """A bundle that takes any task, whose chunk is the task's token count, then twice that, for each motor.

    It was exported for the first of `known_tasks`, and holds no tokenizer, so it runs only those tasks.
    """
    path.mkdir(parents=True)
    scale = np.array([[1.0], [2.0]], np.float32) * np.ones(3, np.float32)
    np.save(path / "model.npy", scale)
    task, ids = next(iter(known_tasks.items()))
    save_file({OBS_STATE: np.zeros(3, np.float32), ACTION: len(ids) * scale}, path / TEST_CASE)
    rows = max(i for ids in known_tasks.values() for i in ids) + 1
    save_file({"embeddings": np.zeros((rows, 1), np.float32)}, path / EMBEDDINGS)
    (path / KNOWN_TASKS).write_text(json.dumps(known_tasks))
    manifest = BundleManifest(
        backend="numpy",
        runtime=RUNTIME,
        runtime_imports=[__name__],
        programs={"model": ProgramFiles("model.npy")},
        runs=[ProgramRun("model", "model", [TASK_LENGTH, OBS_STATE], [ACTION])],
        task_tokens=TaskTokens([], 8),
        task=task,
        action_scale=[1.0] * 3,
        tolerance=1e-6,
    )
    Bundle(path, manifest).write()
    return path


@RobotConfig.register_subclass("recording_robot")
@dataclass
class RecordingRobotConfig(MockRobotConfig):
    # A JSON-lines file of what happens to the robot: connect, each action sent, disconnect.
    log: str = ""
    random_values: bool = False
    # A bundle's test case: the robot has a camera for each of its images, which shows its last frame.
    frames: str = ""


class RecordingRobot(MockRobot):
    """A mock robot that writes what it is told to `config.log`."""

    config_class = RecordingRobotConfig
    name = "recording_robot"

    @cached_property
    def _images(self) -> dict[str, np.ndarray]:
        if not self.config.frames:
            return {}
        prefix = f"{OBS_IMAGES}."
        images = {
            k.removeprefix(prefix): v
            for k, v in load_file(self.config.frames).items()
            if k.startswith(prefix)
        }
        # A test case of several control ticks holds an image per tick (see `BundleManifest.history`).
        return {name: image if image.ndim == 3 else image[-1] for name, image in images.items()}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {name: image.shape for name, image in self._images.items()}

    def get_observation(self):
        return {**super().get_observation(), **self._images}

    def _log(self, event: str, value: object = None) -> None:
        with open(self.config.log, "a") as log:
            log.write(json.dumps([event, value]) + "\n")

    def connect(self, calibrate: bool = True) -> None:
        super().connect(calibrate)
        self._log("connect")

    def send_action(self, action):
        self._log("action", action)
        return super().send_action(action)

    def disconnect(self) -> None:
        super().disconnect()
        self._log("disconnect")


def read_log(path: Path) -> list[list]:
    """The events a `RecordingRobot` wrote, if any."""
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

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

"""Export Praxis-1 as small programs that run its sampler for one chunk, over its window of two chunks.

Praxis-1 denoises the video and the actions of the next chunk together with the chunk the robot just executed:
with `max_context_chunks=1`, as the released checkpoints run, its window holds that executed chunk and the next
one. It reads the executed chunk as the video latents of its last 21 camera frames, after an anchor latent of
the first of them, and each arm's pose at the start of each chunk. The bundle keeps those frames and states, and
the current ones (`RunPlan.history`). The noise of both chunks is one flat noise input.

One chunk runs as these programs, which pass their values to each other by name:

::

    encode                        the kept frames and states -> the anchor latent, the clean latents, the proprio
    start                         the noise -> the starting video latents and actions of both chunks
    sample                        the Euler steps but the last update: the played chunk's latents, actions and
                                  last velocities
    actions                       the last update, and the actions in robot units

`sample` runs the Euler steps in one program, up to the last update, which `actions` takes. Each step runs the
encoder tower for the task's text and, with guidance, for the blank caption of the unguided pass, the action
expert on each pass whose actions the step combines, and the decoder tower on each pass whose video it
combines. The last step's video moves no action, so it runs no decoder, and only the passes whose action
velocities it combines: without guidance of the actions, only the task's text.

The first chunk after a reset has no executed chunk: the policy denoises a window of one chunk. That chunk is
the first chunk of the two-chunk window, which reads neither the clean latents nor the second chunk. After a
reset the bundle fills the kept frames with the first one, so `encode` reads the current frame as the anchor
frame, as the policy does. The first chunk runs `sample_first` and `actions_first`, which play the first chunk
of the window, and `actions_first` its 21 actions, where `actions` plays the second chunk's 24 (`first_runs`).

The policy returns one chunk of the window, and nothing that reaches its actions reads the other noised chunk:
a noised chunk attends only the global tokens, the clean chunks before it and itself, in both towers and in the
action expert, and no other token attends it. So `sample` runs the towers and the expert on the chunk the robot
plays alone, at its rotary positions in the window, and steps only that chunk's latents and actions. On a GPU,
`sample_first` and `sample` share the expert banks, nearly all their weights. With `--weights_as_inputs`, ExecuTorch's
CUDA backend shares all their weights, and TensorRT still only the banks.

The programs hold the text of the exported task. With more tasks in `--known_tasks`, the sample programs take the task's
text instead, as the rows of a table of every known task's text (`task_tokens`, without a tokenizer), padded to the
longest, and hide the padded rows from attention. The bundle then runs any of those tasks, and only those.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
from collections.abc import Iterator
from types import ModuleType
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.bundle import NOISE, TASK_EMBEDDINGS, TASK_LENGTH, ProgramRun
from lerobot.export import (
    ActionChunkRecipe,
    ExecuTorchTensorRTConfig,
    Part,
    ProgramCheck,
    RunPlan,
    TaskTokenData,
    TestCase,
    in_float32,
    play_from_reset,
    preprocessor_renames,
    random_frame,
    torch_tensorrt_has_setting,
)
from lerobot.processor import (
    PolicyProcessorPipeline,
    policy_output_to_transition,
    transition_to_policy_action,
)
from lerobot.utils.constants import ACTION, OBS_STATE

from .modeling_praxis import _praxis_numerics
from .praxis_core import bimanual, layers as praxis_layers, single_arm, vae as praxis_vae
from .praxis_core.action_expert import run_expert_on_taps_k
from .praxis_core.robot_io import FRAMES_PER_TOKEN, contiguous_chunk_geometry, text_encoder_prompt
from .praxis_core.sampler import (
    ACTION_SALT,
    VIDEO_SALT,
    guidance_combine,
    seeded_normal,
    video_step_of_action_step,
    window_time_grid,
)
from .processor_praxis import tile_frames, tile_frames_bimanual

if TYPE_CHECKING:
    from lerobot.export import ExportConfig

    from .configuration_praxis import PraxisConfig
    from .modeling_praxis import PraxisPolicy
    from .praxis_core.backbone import TapFeatures
    from .praxis_core.model import PraxisModel

logger = logging.getLogger(__name__)

# The chunks of the window with one executed chunk as context.
WINDOW_CHUNKS = 2
# The first chunk after a reset, the second, and the third, the first whose window drops frames.
CHUNKS = 3

ANCHOR, CLEAN, PROPRIO = "anchor", "clean", "proprio"
VIDEO, ACTIONS = "video_sample", "action_sample"
# The chunk of the window the robot plays: the first after a reset, the second after that.
FIRST_CHUNK, LATER_CHUNK = 0, WINDOW_CHUNKS - 1

# The parts that hold the towers' mixture-of-experts layers.
MOE_PARTS = ("sample_first", "sample")
# The Torch-TensorRT setting that runs the grouped matrix multiplies of those layers inside TensorRT.
GROUPED_MM_KERNEL = "grouped_mm_kernel"
# The module that registers the TensorRT plugin of their top-k sum.
TOP_K_SUM_MODULE = "lerobot.policies.praxis.export_top_k_sum"
# The module that registers the TensorRT plugin of their row gather.
TAKE_ROWS_MODULE = "lerobot.policies.praxis.export_take_rows"
# The module that registers the TensorRT plugin of their row gather, gate and up products and SwiGLU in one kernel.
EXPERT_GATE_UP_MODULE = "lerobot.policies.praxis.export_expert_gate_up"
# The module that registers the TensorRT plugins of the autoencoder's norm steps and patch averages.
AUTOENCODER_KERNELS_MODULE = "lerobot.policies.praxis.export_autoencoder_kernels"
# The module that registers the TensorRT plugins of the float8 rounding of the experts' rows (--quantize=fp8).
FLOAT8_ROWS_MODULE = "lerobot.policies.praxis.export_float8_rows"
# The module that registers the TensorRT plugin of the float8 experts' grouped GEMMs (--quantize=fp8).
FLOAT8_GROUPED_MM_MODULE = "lerobot.policies.praxis.export_float8_grouped_mm"
# The module that registers the TensorRT plugin of the float8 experts' row gather, gate and up products and SwiGLU in
# one kernel (--quantize=fp8).
FLOAT8_GATE_UP_MODULE = "lerobot.policies.praxis.export_float8_gate_up"
# The module that registers the TensorRT plugins of the NVFP4 experts (--quantize=nvfp4).
NVFP4_MODULE = "lerobot.policies.praxis.export_nvfp4"


# ---------------------------------------------------------------------------
# Poses: the NumPy conversions of the processors and the session, as tensor operations
# ---------------------------------------------------------------------------


def _quat_mul_xyzw(p: Tensor, q: Tensor) -> Tensor:
    """`Rotation.quat_mul_xyzw`."""
    p0, p1, p2, p3 = p.unbind(-1)
    q0, q1, q2, q3 = q.unbind(-1)
    c0 = p1 * q2 - p2 * q1
    c1 = p2 * q0 - p0 * q2
    c2 = p0 * q1 - p1 * q0
    w = p3 * q3 - p0 * q0 - p1 * q1
    return torch.stack(
        [p3 * q0 + q3 * p0 + c0, p3 * q1 + q3 * p1 + c1, p3 * q2 + q3 * p2 + c2, w - p2 * q2], dim=-1
    )


def _euler_xyz_to_quat_xyzw(rpy: Tensor) -> Tensor:
    """`Rotation.euler_xyz_to_quat_xyzw`."""
    zeros = torch.zeros_like(rpy[..., 0])
    quat = None
    for axis in range(3):
        half = rpy[..., axis] / 2
        parts = [zeros, zeros, zeros, half.cos()]
        parts[axis] = half.sin()
        element = torch.stack(parts, dim=-1)
        quat = element if quat is None else _quat_mul_xyzw(element, quat)
    return cast(Tensor, quat)


def _unit_quat_xyzw(q: Tensor) -> Tensor:
    """`Rotation._unit_quat_xyzw`."""
    x, y, z, w = q.unbind(-1)
    return q / (x * x + y * y + z * z + w * w).sqrt()[..., None]


def _quat_xyzw_matrix(q: Tensor) -> Tensor:
    """`Rotation._quat_xyzw_matrix`: the rows of the matrix of a unit quaternion."""
    x, y, z, w = q.unbind(-1)
    x2, y2, z2, w2 = x * x, y * y, z * z, w * w
    xy, zw, xz, yw, yz, xw = x * y, z * w, x * z, y * w, y * z, x * w
    rows = [
        [x2 - y2 - z2 + w2, 2 * (xy - zw), 2 * (xz + yw)],
        [2 * (xy + zw), -x2 + y2 - z2 + w2, 2 * (yz - xw)],
        [2 * (xz - yw), 2 * (yz + xw), -x2 - y2 + z2 + w2],
    ]
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def _matrix_to_quat_xyzw(m: Tensor) -> Tensor:
    """`Rotation.matrix_to_quat_xyzw`: the quaternion of each branch, picked by the largest component."""
    trace = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    branches = []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        q = [torch.zeros_like(trace)] * 4
        q[i] = 1 - trace + 2 * m[..., i, i]
        q[j] = m[..., j, i] + m[..., i, j]
        q[k] = m[..., k, i] + m[..., i, k]
        q[3] = m[..., k, j] - m[..., j, k]
        branches.append(torch.stack(q, dim=-1))
    branches.append(
        torch.stack(
            [
                m[..., 2, 1] - m[..., 1, 2],
                m[..., 0, 2] - m[..., 2, 0],
                m[..., 1, 0] - m[..., 0, 1],
                1 + trace,
            ],
            dim=-1,
        )
    )
    choice = torch.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], trace], dim=-1).argmax(dim=-1)
    picked = torch.stack(branches, dim=-2).gather(-2, choice[..., None, None].expand(*choice.shape, 1, 4))
    return _unit_quat_xyzw(picked.squeeze(-2))


def _session_poses(states: Tensor, arms: int) -> Tensor:
    """The pose8 of each arm `(..., arms, 8)` the session reads from DROID rows of `7 * arms` values, float32.

    `droid7_to_pose8` of the pose processor step, in float64, then on the single-arm rig `pose8_to_model` of
    its session.
    """
    droid = states.double().unflatten(-1, (arms, 7))
    rotation = _quat_xyzw_matrix(_euler_xyz_to_quat_xyzw(droid[..., 3:6]))
    quat_xyzw = _matrix_to_quat_xyzw(rotation)
    pose8 = torch.cat(
        [droid[..., :3], quat_xyzw[..., [3, 0, 1, 2]], droid[..., 6:7].clamp(0, 1)], dim=-1
    ).float()
    if arms > 1:
        return pose8
    rotation = _quat_xyzw_matrix(_unit_quat_xyzw(pose8.double()[..., [4, 5, 6, 3]]))
    quat_wxyz = _matrix_to_quat_xyzw(rotation)[..., [3, 0, 1, 2]]
    return torch.cat(
        [pose8[..., :3].double(), quat_wxyz, pose8[..., 7:8].double().clamp(0, 1)], dim=-1
    ).float()


def _proprio(pose8: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    """`proprio_tensors` of the session: `pose8_to_10d` of each arm, then the mean and std normalization, in
    float32 as NumPy runs them."""
    quat = pose8[..., 3:7]
    quat = quat / (quat.square().sum(-1, keepdim=True).sqrt() + 1e-8)
    w, x, y, z = quat.unbind(-1)
    columns = [
        [1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)],
        [2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)],
    ]
    rot6d = torch.stack([value for column in columns for value in column], dim=-1)
    rows = torch.cat([pose8[..., :3], rot6d, pose8[..., 7:8]], dim=-1).flatten(-2)
    return (rows - mean) / std.clamp(min=1e-6)


def _rot6d_to_matrix(r6: Tensor) -> Tensor:
    """`rot6d_to_matrix`: Gram-Schmidt on the two columns, in float64."""
    a0, a1 = r6[..., :3].double(), r6[..., 3:6].double()
    c0 = a0 / (a0.square().sum(-1, keepdim=True).sqrt() + 1e-8)
    a1 = a1 - (c0 * a1).sum(-1, keepdim=True) * c0
    c1 = a1 / (a1.square().sum(-1, keepdim=True).sqrt() + 1e-8)
    return torch.stack([c0, c1, torch.linalg.cross(c0, c1)], dim=-1)


def _matrix_to_euler_xyz(r: Tensor) -> Tensor:
    """`Rotation.matrix_to_euler_xyz`."""
    pitch = (-r[..., 2, 0]).clamp(-1, 1).asin()
    regular = pitch.cos().abs() > 1e-6
    roll = torch.where(regular, torch.atan2(r[..., 2, 1], r[..., 2, 2]), torch.zeros_like(pitch))
    yaw = torch.where(
        regular, torch.atan2(r[..., 1, 0], r[..., 0, 0]), torch.atan2(-r[..., 0, 1], r[..., 1, 1])
    )
    return torch.stack([roll, pitch, yaw], dim=-1)


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------


class _Encode(nn.Module):
    """The kept camera frames and states in; the anchor latent, the clean latents and the proprio out.

    The executed chunk is the first `executed` kept frames, which the session encodes as the clean latents,
    after the first of them alone as the anchor. The autoencoder is causal and encodes the first frame alone,
    so the first clean latent is that anchor latent. Each frame becomes its tiles as the preprocessor makes
    them, side by side in the order of the cameras. The proprio is the normalized pose at the first kept frame
    and at the current one, the last.

    Args:
        policy (`PraxisPolicy`):
            The policy, with its frozen autoencoder loaded.
        executed (`int`):
            The camera frames of the executed chunk.
    """

    def __init__(self, policy: PraxisPolicy, executed: int):
        super().__init__()
        vae = policy.vae
        # The autoencoder is no submodule of the policy. Only the modules `encode_eager` runs, its encoder half,
        # are registered, so the program holds none of the decoder's weights.
        object.__setattr__(self, "vae", vae)
        self.vae_encoder = nn.ModuleList([vae.encoder, vae.conv1])
        self.tile_height, self.tile_width = (int(size) for size in policy.variant.tile_size)
        self.aspect_tol = float(policy.variant.aspect_tol)
        self.antialias = bool(policy.variant.antialias)
        self.arms = policy.config.n_arms
        self.executed = executed
        self.register_buffer("mean", torch.from_numpy(policy.stats.proprio_mean), persistent=False)
        self.register_buffer("std", torch.from_numpy(policy.stats.proprio_std), persistent=False)

    def forward(self, *inputs: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        *cameras, states = inputs
        frames = [camera[: self.executed].permute(0, 3, 1, 2) for camera in cameras]
        if self.arms > 1:
            tiles = tile_frames_bimanual(
                frames, self.tile_height, self.tile_width, self.aspect_tol, self.antialias
            )
        else:
            tiles = [
                tile_frames(view, self.tile_height, self.tile_width, self.aspect_tol, self.antialias)
                for view in frames
            ]
        clip = torch.cat(tiles, dim=-1).float().permute(1, 0, 2, 3).unsqueeze(0)
        # In one pass: chunk by chunk, TensorRT spent about as long carrying each chunk's causal context over to
        # the next, in slices and copies, as on the convolutions.
        clean = self.vae.encode_eager(clip, streamed=False)
        anchor = clean[:, :, :1].contiguous()
        poses = _session_poses(torch.stack([states[0], states[-1]]), self.arms)
        return anchor, clean, _proprio(poses, self.mean, self.std)[None]


class _Start(nn.Module):
    """The flat noise in; the starting video latents and actions of the window, float32, out."""

    def __init__(self, video_shape: tuple[int, ...], action_shape: tuple[int, ...]):
        super().__init__()
        self.video_shape = video_shape
        self.action_shape = action_shape

    def forward(self, noise: Tensor) -> tuple[Tensor, Tensor]:
        video, actions = noise.split([math.prod(self.video_shape), math.prod(self.action_shape)])
        return video.view(self.video_shape), actions.view(self.action_shape)


def _guided(velocities: list[Tensor], scale: float) -> Tensor:
    """The guided velocity of the guided pass and, if any, the unguided one, as the sampler combines them."""
    return velocities[0] if len(velocities) == 1 else guidance_combine(velocities[0], velocities[1], scale)


class _Sample(nn.Module):
    """The window's latents, actions and proprio, the clean latents unless the robot plays the first chunk, the
    decoder rotary table of the chunk it plays, and the time grid, then the actions' own one if they take more
    steps, in; that chunk's latents and actions before the last Euler step of the actions, and the action velocity
    of each pass that step combines, out. With one step, which runs no decoder, there is no table.

    It runs `PraxisModel.sample_window_joint` for the played chunk up to its last update: on each step the encoder
    tower for the task's text and, with guidance, for the blank caption, and the action expert on the taps of each
    pass whose actions the step combines; on every step but the last, the decoder tower for each pass whose video
    the step combines, and the Euler step. Without guidance of the actions, the sampler takes the guided pass's
    action velocity as it is, so the blank caption's pass runs no expert. The last step runs only the passes whose
    action velocities it combines. The program holds the texts, or with several known tasks takes the task's text
    and its count of real rows (`task_embeddings`, `task_length`) after the proprio, and hides the padded rows
    from attention when the texts come padded (`masked`). With more action steps than steps, each action step runs
    the expert on the taps of its video step (`video_step_of_action_step`), at its own time.

    The passes of a step run the encoder tower together (`EncoderTower.forward_chunk_causal_pair`), so each of its
    mixture-of-experts blocks reads its routed experts' weights once for both captions, and the decoder tower as one
    batch.

    The latents the last step reads move no action after it, but they are the only output the decoder tower
    reaches directly, so the check of the program on its own (`ProgramCheck`) sees that tower through them.

    The towers and the expert run on the played chunk alone, at its positions in the window, with the clean
    chunks before it (`first_chunk` of `EncoderTower.forward_chunk_causal_pair` and of `run_expert_on_taps_k`, and
    the decoder's rotary table of the chunk, `DecoderTower.rope_table`): no other token attends a noised chunk, so
    each gets its velocities of the whole window up to rounding, since attention sums over fewer keys.

    Args:
        chunk (`int`):
            The window's chunk the robot plays: the first after a reset, the second after that.
        action_steps (`int`):
            The Euler steps of the actions, at least `steps`.
        masked (`bool`):
            Whether the task's text, an input when `texts[0]` is None, comes padded to more rows than it has.
    """

    def __init__(
        self,
        model: PraxisModel,
        texts: list[Tensor],
        steps: int,
        video_passes: int,
        video_scale: float,
        action_passes: int,
        action_scale: float,
        chunk: int,
        action_steps: int,
        masked: bool,
    ):
        super().__init__()
        self.encoder = model.backbone.encoder
        self.expert = model.action_expert
        if steps > 1:
            self.decoder = model.backbone.decoder
        self.steps = steps
        self.video_passes, self.video_scale = video_passes, video_scale
        self.action_passes, self.action_scale = action_passes, action_scale
        self.chunk = chunk
        self.action_steps = action_steps
        self.masked = masked
        self.register_buffer("text", texts[0])
        self.register_buffer("text_uncond", texts[1] if len(texts) > 1 else None)

    def forward(
        self, anchor: Tensor, video: Tensor, actions: Tensor, proprio: Tensor, *inputs: Tensor
    ) -> tuple[Tensor, ...]:
        dtype = self.encoder.registers.dtype
        text, length = self.text, None
        if text is None:
            (task, task_length), inputs = inputs[:2], inputs[2:]
            text, length = task.to(dtype)[None], task_length if self.masked else None
        clean, inputs = (inputs[0], inputs[1:]) if self.chunk else (None, inputs)
        rope, *grid = inputs if self.steps > 1 else (None, *inputs)
        times, step_sizes, action_grid = (
            grid[: self.steps],
            grid[self.steps : 2 * self.steps - 1],
            grid[2 * self.steps - 1 :],
        )
        action_times, action_step_sizes = (
            (action_grid[: self.action_steps], action_grid[self.action_steps :])
            if action_grid
            else (times, step_sizes)
        )
        frames = video.shape[2] // WINDOW_CHUNKS
        video = video.narrow(2, self.chunk * frames, frames)
        actions = actions.narrow(0, self.chunk * frames, frames)
        proprio = proprio.narrow(1, self.chunk, 1)
        anchor, clean = anchor.to(dtype), None if clean is None else clean.to(dtype)
        texts = [text] if self.text_uncond is None else [text, self.text_uncond]
        lengths = [length, None]
        contexts = [praxis_layers.ContextCache() for _ in texts]
        action_velocities: list[Tensor] = []
        j = 0
        for i, time in enumerate(times):
            last = i == self.steps - 1
            noised, timesteps = video.to(dtype), time.to(dtype).expand(1, 1)
            n = self.action_passes if last else len(texts)
            encoded = self.encoder.forward_chunk_causal_pair(
                texts[:n],
                anchor,
                clean,
                noised,
                timesteps,
                contexts=contexts[:n],
                first_chunk=self.chunk,
                text_lengths=lengths[:n],
            )
            while j < self.action_steps and video_step_of_action_step(j, self.steps, self.action_steps) == i:
                action_velocities = [
                    self._expert(taps, actions, action_times[j], proprio)
                    for _, taps in encoded[: self.action_passes]
                ]
                if j < self.action_steps - 1:
                    actions = actions + action_step_sizes[j] * _guided(action_velocities, self.action_scale)
                j += 1
            if last:
                break
            conds = [cond for cond, _ in encoded]
            passes = torch.cat(conds[: self.video_passes])
            video_velocities = self.decoder.forward_chunk_causal(
                noised.expand(len(passes), -1, -1, -1, -1),
                passes,
                time.to(dtype).expand(len(passes), 1),
                rope=rope,
            ).float()
            video = video + step_sizes[i] * _guided(list(video_velocities.split(1)), self.video_scale)
        return video, actions, *action_velocities

    def _expert(self, taps: TapFeatures, actions: Tensor, time: Tensor, proprio: Tensor) -> Tensor:
        """The action velocity of one pass, float32, on that pass's taps of the played chunk."""
        return run_expert_on_taps_k(
            self.expert,
            taps.taps,
            taps.embeddings,
            taps.rope_ids,
            global_spans=taps.global_spans,
            noised_span=taps.noised_span,
            clean_span=taps.clean_span,
            n_chunks=1,
            frames_per_chunk=taps.frames_per_chunk,
            tokens_per_frame=taps.tokens_per_frame,
            noised_actions=actions[None],
            action_t_per_chunk=time.expand(1, 1),
            proprio_per_chunk=proprio,
            first_chunk=self.chunk,
            text_bias=taps.text_bias,
        ).float()[0]


class _Actions(nn.Module):
    """The actions, their velocities of each pass, the last step and the kept states in; the actions the robot
    plays, in robot units, out.

    It takes the last Euler step, then does what the session and the command processor step do with the actions
    of the chunk: unpack the action tokens to rows, undo the normalization, compose each arm's rows with its
    current pose, and turn each pose into the DROID `[x, y, z, roll, pitch, yaw, gripper]` of that arm. The first
    chunk after a reset plays the first chunk of the window, whose first token stands for its anchor frame and
    gives one row.

    Args:
        policy (`PraxisPolicy`):
            The policy.
        first (`bool`):
            Whether this is the first chunk after a reset.
    """

    def __init__(self, policy: PraxisPolicy, first: bool):
        super().__init__()
        config = policy.config
        self.action_scale = policy.sampler_settings.cfg_scale
        self.tokens = int(config.model_config["chunking"]["latents_per_chunk"])
        self.first = first
        self.arms = config.n_arms
        rig = _rig(config)
        self.width, self.grips = rig.ACTION_DIM, rig.GRIP_DIMS.tolist()
        normalized = torch.zeros(self.width, dtype=torch.bool)
        normalized[rig.q99_dims(config.model_config)] = True
        stats = policy.stats
        self.register_buffer("normalized", normalized, persistent=False)
        self.register_buffer("low", torch.from_numpy(stats.action_q01[: self.width]), persistent=False)
        self.register_buffer("high", torch.from_numpy(stats.action_q99[: self.width]), persistent=False)

    def forward(self, actions: Tensor, *inputs: Tensor) -> Tensor:
        *velocities, step, states = inputs
        actions = actions + step * _guided(list(velocities), self.action_scale)
        rows = actions.view(self.tokens, FRAMES_PER_TOKEN, -1)[..., : self.width].flatten(0, 1)
        if self.first:
            rows = torch.cat([rows[:1], rows[FRAMES_PER_TOKEN:]])
        clipped = torch.where(self.normalized, rows.clamp(-1, 1), rows)
        relative = torch.where(
            self.normalized, (clipped + 1.0) / 2.0 * (self.high - self.low) + self.low, clipped
        )
        poses = _session_poses(states[-1], self.arms)
        arms = []
        for arm, (pose8, grip) in enumerate(zip(poses, self.grips, strict=True)):
            rel = relative[:, arm * single_arm.ACTION_DIM : (arm + 1) * single_arm.ACTION_DIM]
            anchor_rotation = _quat_xyzw_matrix(_unit_quat_xyzw(pose8.double()[[4, 5, 6, 3]]))
            xyz = (rel[:, :3].double() + pose8[:3].double()).float()
            rotation = (_rot6d_to_matrix(rel[:, 3:9]) @ anchor_rotation).float()
            rpy = _matrix_to_euler_xyz(rotation.double())
            arms += [xyz.double(), rpy, relative[:, grip, None].clamp(0, 1).double()]
        return torch.cat(arms, dim=-1).float()


def _decoder_rope(chunk: int) -> str:
    """The constant of the decoder's rotary table of the window's chunk `chunk`."""
    return f"decoder_rope_{chunk}"


def _rig(config: PraxisConfig) -> ModuleType:
    """The rig module of the checkpoint: `single_arm` (DROID) or `bimanual` (YAM)."""
    return bimanual if config.n_arms > 1 else single_arm


def _check_config(config: PraxisConfig) -> None:
    """Refuse a setting whose sessions the programs do not run."""
    if config.embodiment not in ("single_arm", "bimanual"):
        raise ValueError(
            f"Praxis-1's export runs the single_arm (DROID) and bimanual (YAM) rigs, not "
            f"embodiment={config.embodiment!r}."
        )
    if config.max_context_chunks != 1:
        raise ValueError(
            f"Praxis-1's export runs a window of the executed chunk and the next one, as the released "
            f"checkpoints run, not max_context_chunks={config.max_context_chunks}. Export it with "
            "--policy.max_context_chunks=1."
        )
    if config.n_action_steps != config.chunk_size:
        raise ValueError(
            f"With n_action_steps={config.n_action_steps} below chunk_size={config.chunk_size}, every chunk of "
            "Praxis-1 starts without context, which its export does not run. Export it with "
            f"--policy.n_action_steps={config.chunk_size}."
        )


def _check_torch_tensorrt(cfg: ExportConfig) -> None:
    """Refuse an environment without Torch-TensorRT, and say what runs slower with an older one.

    Warn if it converts no stable sort (pytorch/TensorRT#5020), or, for a policy that is not quantized, has no
    `grouped_mm_kernel` setting (pytorch/TensorRT#5021): every mixture-of-experts layer then splits its program. The
    float8 and NVFP4 experts run in plugins, not as grouped matrix multiplies. Warn if it has no
    `torch_tensorrt.kernels.triton_op`: the export then cannot make the plugins of the mixture-of-experts layers'
    top-k sum (`export_top_k_sum`) and row gather (`export_take_rows`), nor those of the autoencoder's norm steps and
    patch averages (`export_autoencoder_kernels`), and keeps all of them in PyTorch, which is slower (TensorRT fuses
    the sum with the next block's norm into a slower kernel, and runs each norm step as several kernels).
    """
    try:
        import torch_tensorrt
    except ImportError as error:
        raise cfg.backend.install_error(error) from error
    from torch_tensorrt.dynamo.conversion import DYNAMO_CONVERTERS

    sort = torch.ops.aten.sort.stable in DYNAMO_CONVERTERS
    grouped_mm = cfg.quantize is not None or torch_tensorrt_has_setting(GROUPED_MM_KERNEL)
    missing = [pr for pr, has in (("#5020", sort), ("#5021", grouped_mm)) if not has]
    if missing:
        logger.warning(
            "Torch-TensorRT %s lacks pytorch/TensorRT%s (not merged yet), so every mixture-of-experts layer of "
            "Praxis-1 splits its program into TensorRT engines with ExecuTorch CUDA backend programs between them, "
            "which is much slower.",
            torch_tensorrt.__version__,
            " and ".join(missing),
        )
    if getattr(getattr(torch_tensorrt, "kernels", None), "triton_op", None) is None:
        logger.warning(
            "Torch-TensorRT %s has no torch_tensorrt.kernels.triton_op (pytorch/TensorRT#4435, in Torch-TensorRT "
            "2.15), so the top-k sum and the row gather of Praxis-1's mixture-of-experts layers (with "
            "dispatch_chunk_size set, as in the released checkpoints) and the norm steps and patch averages of its "
            "autoencoder stay in PyTorch, which is slower than their plugins.",
            torch_tensorrt.__version__,
        )


def _top_k_sum_plugin() -> praxis_layers.TopKSum | None:
    """The top-k sum of the mixture-of-experts layers as one TensorRT plugin (`export_top_k_sum`), if there is one."""
    from . import export_top_k_sum

    return export_top_k_sum.TOP_K_SUM


def _float8_rows_plugin() -> praxis_layers.Float8Rows | None:
    """The float8 rounding of the experts' rows as TensorRT plugins (`export_float8_rows`), if there are such."""
    from . import export_float8_rows

    return export_float8_rows.FLOAT8_ROWS


def _float8_grouped_mm_plugin() -> praxis_layers.Float8GroupedMM | None:
    """The float8 experts' grouped GEMMs as one TensorRT plugin (`export_float8_grouped_mm`), if there is one."""
    from . import export_float8_grouped_mm

    return export_float8_grouped_mm.FLOAT8_GROUPED_MM


def _float8_gate_up_plugin() -> praxis_layers.Float8GateUp | None:
    """The float8 experts' row gather, gate and up products and SwiGLU as one TensorRT plugin
    (`export_float8_gate_up`), if there is one."""
    from . import export_float8_gate_up

    return export_float8_gate_up.FLOAT8_GATE_UP


def _nvfp4_plugins() -> praxis_layers.Nvfp4Kernels | None:
    """The NVFP4 experts' steps as TensorRT plugins (`export_nvfp4`), if there are such."""
    from . import export_nvfp4

    return export_nvfp4.NVFP4_KERNELS


def _take_rows_plugin() -> praxis_layers.TakeRows | None:
    """The mixture-of-experts row gather as one TensorRT plugin (`export_take_rows`), if there is one."""
    from . import export_take_rows

    return export_take_rows.TAKE_ROWS


def _expert_gate_up_plugin() -> praxis_layers.ExpertGateUp | None:
    """The mixture-of-experts row gather, gate and up products and SwiGLU as one TensorRT plugin
    (`export_expert_gate_up`), if there is one."""
    from . import export_expert_gate_up

    return export_expert_gate_up.EXPERT_GATE_UP


def _autoencoder_kernel_plugins() -> praxis_vae.AutoencoderKernels | None:
    """The autoencoder's norm steps and patch averages as TensorRT plugins (`export_autoencoder_kernels`), if there
    are such."""
    from . import export_autoencoder_kernels

    return export_autoencoder_kernels.AUTOENCODER_KERNELS


class PraxisExportRecipe(ActionChunkRecipe):
    """Praxis-1 as small programs that run its sampler for one chunk: see this module's documentation.

    The test case plays the first chunks of an episode from a reset, tick by tick, with the policy's own
    `select_action` as `lerobot-rollout` calls it, and the noise the policy draws for each chunk. Before the parts
    are traced, they are run the way the bundle runs them, on the test case and on other random frames and noise,
    and must play the same actions within the tolerance. In bfloat16 and float16, the `sample` program is also
    checked on its own (`ProgramCheck`).
    """

    # In bfloat16, the 27B mixture of experts amplifies rounding over the test case's 3 chunks. Measured with the
    # steps as separate programs: on one test case, eager PyTorch fed inputs moved by one rounding step played
    # actions up to 0.55 away, and a correct TensorRT bundle 0.62 (0.82 on another), while a bundle whose encoder
    # tower skipped a block or swapped its keys and values moved them by about 1.0. So `sample` is also checked on
    # its own: on the DROID checkpoint, a zeroed decoder or a skipped block of either tower moved an output of it
    # by 3.2 to 26 times what rounding does, where the check allows 3. The test case only catches a bundle that
    # runs its parts far wrong: zeroed velocities moved the actions by 3.9 and swapped cameras by 1.6.
    bfloat16_tolerance = 1.0
    # `--quantize=fp8` keeps the towers' routed experts in float8 (`RoutedExperts.to_float8`), the largest share of
    # the work, and everything else in the checkpoint's dtype. The parts are quantized before they are checked,
    # so `sample` is still checked on its own: its compiled program against its own float8 experts in PyTorch.
    # `--quantize=nvfp4` keeps them in NVFP4 as the original implementation's NVFP4 inference packs them
    # (`RoutedExperts.to_nvfp4`), with their input rows rounded to NVFP4 too. Both run only in TensorRT plugins.
    quantizations = ("fp8", "nvfp4")
    # The mixture-of-experts router scores in float32 and keeps its top experts, and TF32's rounding could keep
    # others, so the programs stay float32, as the policy does (`modeling_praxis._praxis_numerics`).
    tf32 = False
    policy: PraxisPolicy

    @classmethod
    def load(cls, cfg: ExportConfig) -> PraxisExportRecipe:
        """Refuse a setting this recipe cannot export before any weight loads, then load the policy."""
        _check_config(cast("PraxisConfig", cfg.policy))
        dtype = cast("PraxisConfig", cfg.policy).dtype
        if (
            cfg.quantize in ("fp8", "nvfp4")
            and isinstance(cfg.backend, ExecuTorchTensorRTConfig)
            and dtype not in (None, torch.bfloat16)
        ):
            # Its plugins take bfloat16 rows. Without them the experts fall back to PyTorch code TensorRT cannot build.
            # None keeps the checkpoint's dtype, which `parts` checks once the policy is loaded.
            raise ValueError(
                f"Praxis-1's --quantize={cfg.quantize} with TensorRT needs a bfloat16 policy, not {dtype}."
            )
        if isinstance(cfg.backend, ExecuTorchTensorRTConfig):
            _check_torch_tensorrt(cfg)
        if cfg.quantize in ("fp8", "nvfp4") and not isinstance(cfg.backend, ExecuTorchTensorRTConfig):
            raise ValueError(
                f"Praxis-1's --quantize={cfg.quantize} runs its experts in TensorRT plugins, so it needs the "
                "executorch_tensorrt backend."
            )
        if cfg.max_task_tokens is not None:
            # The bundle runs only the tasks known at export, each padded to the longest, so a budget adds only padding.
            raise ValueError(
                "--max_task_tokens applies only to a policy whose bundle takes any task, such as pi0.5."
            )
        return cast(PraxisExportRecipe, super().load(cfg))

    def __init__(
        self,
        policy: PraxisPolicy,
        preprocessor: PolicyProcessorPipeline,
        postprocessor: PolicyProcessorPipeline,
        cfg: ExportConfig,
    ) -> None:
        """Check that the policy can be exported this way, and make the test case."""
        _check_config(policy.config)
        # The camera frames of the executed chunk: the first chunk of a window spans 21.
        self._executed = contiguous_chunk_geometry(policy.config.chunk_size, WINDOW_CHUNKS)[1][0]
        super().__init__(policy, preprocessor, postprocessor, cfg)
        # The programs hold the frozen modules, and a local path can name the exporter's user.
        if os.path.exists(self.config.vae_id):
            self.config.vae_id = ""
        if os.path.exists(self.config.text_encoder_id):
            self.config.text_encoder_id = ""

    def _reads_task(self, frame: dict[str, np.ndarray]) -> bool:
        # The policy encodes the task with its own text encoder, which the preprocessor's output does not show.
        return True

    def _make_case(self, frame: dict[str, np.ndarray]) -> TestCase:
        config = self.policy.config
        renames = preprocessor_renames(self.preprocessor)
        names = {renames.get(name, name): name for name in self._features}
        self._cameras = [names[key] for key in config.image_keys]
        self._state = names[OBS_STATE]
        height, width = _rig(config).canvas_size(config.model_config)
        with torch.no_grad():
            latent = self.policy.vae.encode(torch.zeros(1, 3, 1, height, width, device=self._device))
        channels, _, latent_height, latent_width = latent.shape[1:]
        self._latents = int(config.model_config["chunking"]["latents_per_chunk"])
        self._video_shape = (1, channels, WINDOW_CHUNKS * self._latents, latent_height, latent_width)
        self._action_shape = (
            WINDOW_CHUNKS * self._latents,
            int(config.model_config["action_expert"]["action_patch_dim"]),
        )
        ticks = [frame, *self._random_ticks()[1:]]
        noise = self._noise(config.seed)
        actions = self._rollout(ticks, config.seed)
        if not np.array_equal(actions, self._rollout(ticks, config.seed)):
            raise ValueError(
                "This Praxis-1 policy plays other actions from the same frames each time, so a compiled copy "
                "cannot be checked against it."
            )
        self._texts = self._encoded_texts()
        self._task_table(frame)
        stacked = {name: np.stack([tick[name] for tick in ticks]) for name in self._features}
        return TestCase(stacked, noise, actions, self._scale())

    def _random_ticks(self) -> list[dict[str, np.ndarray]]:
        """Random frames for every control tick up to the third chunk: 21 actions, then 24, then one."""
        count = self._executed + self.policy.config.chunk_size * (CHUNKS - 2) + 1
        return [random_frame(self._features, self._generator) for _ in range(count)]

    def _noise(self, seed: int) -> np.ndarray:
        """The flat noise of each of the test case's chunks, as the policy draws it with `seed`.

        Chunk `k` draws its video latents and actions with `seeded_normal` and the seed `seed + k`, for the chunks of
        its window. The first chunk's window holds one chunk, so the second chunk of the bundle's window, which it
        does not read, takes other standard normal draws.
        """
        video_shape, action_shape = list(self._video_shape), list(self._action_shape)
        chunks = []
        for k in range(CHUNKS):
            window = 1 if k == 0 else WINDOW_CHUNKS
            video_shape[2], action_shape[0] = window * self._latents, window * self._latents
            video = seeded_normal(video_shape, seed + k, VIDEO_SALT)
            actions = seeded_normal(action_shape, seed + k, ACTION_SALT)
            if window < WINDOW_CHUNKS:
                video_shape[2], action_shape[0] = self._latents, self._latents
                video = torch.cat([video, torch.randn(video_shape, generator=self._generator)], dim=2)
                actions = torch.cat([actions, torch.randn(action_shape, generator=self._generator)])
            chunks.append(torch.cat([video.flatten(), actions.flatten()]))
        return torch.stack(chunks).numpy()

    def _rollout(self, ticks: list[dict[str, np.ndarray]], seed: int, task: str | None = None) -> np.ndarray:
        """The action `lerobot-rollout` plays at each of `ticks` from a reset, the policy seeding its noise with
        `seed`, for `task`, by default the exported one."""
        config = self.policy.config
        saved, config.seed = config.seed, seed
        try:
            self._reset()
            played = []
            with torch.no_grad():
                for frame in ticks:
                    batch = self.preprocessor(self._observation(frame, task or self.task))
                    output = self.policy.select_action(batch)
                    actions = self.postprocessor(
                        transition_to_policy_action(policy_output_to_transition(output))
                    )
                    played.append(actions[0].float().cpu().numpy())
        finally:
            config.seed = saved
        state = self.policy.sessions()[0].state
        if state is None or state.chunk_index != CHUNKS:
            raise ValueError(
                f"The policy ran another number of chunks than {CHUNKS} over the test case's ticks."
            )
        return np.stack(played)

    def _session_text(self) -> Tensor:
        """The text of the session's task as the policy reads it: the session's own, or else the text encoder's."""
        env = self.policy.sessions()[0]
        return (
            env.text if env.text is not None else self.policy._text.encode_text(text_encoder_prompt(env.task))
        )

    def _encoded_texts(self) -> list[Tensor]:
        """The task's text, as the policy's session encoded it, and with guidance the blank caption's."""
        policy = self.policy
        with _praxis_numerics():
            texts = [self._session_text()]
            if policy.sampler_settings.guided:
                texts.append(policy._text.encode_uncond())
        return [text.to(self._device, policy.model.dtype) for text in texts]

    def _task_table(self, frame: dict[str, np.ndarray]) -> None:
        """With more than one known task, the text of each as the policy encodes it, for one table of their rows.

        The dataset's tasks are left out: each is a pass of the text encoder, and a dataset can hold thousands.
        """
        # Praxis-1 reads the task, so `_task` always gives one.
        assert self.task is not None
        # The policy strips a task before it encodes it, so a known task with other spacing is the same task.
        known = dict.fromkeys(task.strip() for task in self.cfg.known_tasks)
        known.pop(self.task.strip(), None)
        tasks = [self.task, *known]
        self._task_texts: dict[str, Tensor] = {}
        if len(tasks) == 1:
            return
        self._task_texts = {self.task: self._texts[0]}
        for task in tasks[1:]:
            self._task_texts[task] = self._encoded_task(frame, task)
        self._task_rows = max(int(text.shape[1]) for text in self._task_texts.values())

    def _encoded_task(self, frame: dict[str, np.ndarray], task: str) -> Tensor:
        """The text of `task` as the policy's session encodes it from the preprocessor's output."""
        policy = self.policy
        self._reset()
        with torch.no_grad():
            policy._push_observations(self.preprocessor(self._observation(frame, task)))
        with _praxis_numerics():
            text = self._session_text()
        self._reset()
        return text.to(self._device, policy.model.dtype)

    def _task_values(self, task: str) -> dict[str, np.ndarray]:
        """The `task_embeddings` and `task_length` the bundle makes for `task`: its rows in float32, padded."""
        text = self._task_texts[task][0]
        rows = np.zeros((self._task_rows, text.shape[1]), np.float32)
        rows[: len(text)] = text.float().cpu().numpy()
        return {TASK_EMBEDDINGS: rows, TASK_LENGTH: np.array([len(text)], np.int64)}

    def _scale(self) -> np.ndarray:
        """Robot units per normalized unit of each arm's DROID actions: half the q99 spread of the position and
        the gripper.

        The rotation is not normalized. One unit of its 6D form turns it by about one radian.
        """
        config, stats = self.policy.config, self.policy.stats
        rig = _rig(config)
        spread = np.ones(rig.ACTION_DIM, dtype=np.float32)
        dims = rig.q99_dims(config.model_config)
        spread[dims] = (stats.action_q99[dims] - stats.action_q01[dims]) / 2
        arms = spread.reshape(config.n_arms, single_arm.ACTION_DIM)
        return np.concatenate([np.concatenate([arm[:3], np.ones(3, np.float32), arm[9:]]) for arm in arms])

    def parts(self) -> Iterator[Part]:
        """The parts, after checking that they play the policy's actions as the bundle runs them."""
        tensorrt = isinstance(self.cfg.backend, ExecuTorchTensorRTConfig)
        # The sample programs share the expert banks, nearly all the weights, as inputs: built in, each
        # program would hold its own copy. TensorRT takes only the banks, since it runs the other matrix
        # multiplies faster with their weights built in. The CUDA backend does too, unless --weights_as_inputs
        # makes every weight an input.
        bank_inputs = tensorrt or (self.cfg.backend.device == "cuda" and not self.cfg.weights_as_inputs)
        grouped_mm_kernel = tensorrt and torch_tensorrt_has_setting(GROUPED_MM_KERNEL)
        bfloat16 = self.policy.model.dtype == torch.bfloat16
        if self.cfg.quantize in ("fp8", "nvfp4") and not bfloat16:
            # `load` lets a policy that keeps its checkpoint's dtype through, so that dtype is checked here.
            raise ValueError(
                f"Praxis-1's --quantize={self.cfg.quantize} with TensorRT needs a bfloat16 policy, not "
                f"{self.policy.model.dtype}."
            )
        if self.cfg.quantize == "fp8" and self._float8_grouped_mm() is None:
            raise ValueError(
                "Praxis-1's --quantize=fp8 needs the float8 grouped GEMM plugin (export_float8_grouped_mm), which "
                "this Torch-TensorRT and GPU do not build."
            )
        if self.cfg.quantize == "nvfp4" and self._nvfp4_kernels() is None:
            raise ValueError(
                "Praxis-1's --quantize=nvfp4 needs the NVFP4 plugins (export_nvfp4), which this Torch-TensorRT and "
                "GPU do not build."
            )
        ticks = self._random_ticks()
        # The test case's chunks draw with the seeds `seed` to `seed + CHUNKS - 1`.
        seed = self.policy.config.seed + CHUNKS
        noise = self._noise(seed)
        expected = self._rollout(ticks, seed)
        stacked = {name: np.stack([tick[name] for tick in ticks]) for name in self._features}
        assert self._case.noise is not None
        assert self.task is not None
        cases = [
            (self._case.frame, self._case.noise, self._case.actions, self.task),
            (stacked, noise, expected, self.task),
        ]
        if self._task_texts:
            # Another known task, the one with the fewest rows, so the most padding.
            other = min(
                self._task_texts, key=lambda task: (task == self.task, self._task_texts[task].shape[1])
            )
            cases.append((stacked, noise, self._rollout(ticks, seed, other), other))
        if self.cfg.quantize == "fp8":
            # After the policy played the test case and the ticks, which the parts are checked against.
            for layer in self.policy.modules():
                if isinstance(layer, praxis_layers.RoutedExperts):
                    layer.to_float8()
        elif self.cfg.quantize == "nvfp4":
            for layer in self.policy.modules():
                if isinstance(layer, praxis_layers.RoutedExperts):
                    layer.to_nvfp4()
        with self._plain_pytorch():
            modules = self._modules()
            examples: dict[str, tuple[Tensor, ...]] = {}
            history = dict.fromkeys([*self._cameras, self._state], self._executed + 1)
            for frames, case_noise, case_actions, task in cases:
                task_values = self._task_values(task) if self._task_texts else {}
                actions = play_from_reset(
                    modules,
                    self._chunk_runs(),
                    {**self._constants(), **task_values},
                    history,
                    (),
                    frames,
                    case_noise,
                    examples,
                    self._device,
                )
                difference = float((np.abs(actions - case_actions) / self._case.action_scale).max())
                logger.info(
                    "Parts against the policy over %d ticks of %r: largest difference %.2e (tolerance %g)",
                    len(actions),
                    task,
                    difference,
                    self.tolerance,
                )
                if not difference <= self.tolerance:
                    raise ValueError(
                        "The exported parts of the Praxis-1 policy play other actions than the policy itself "
                        f"(largest difference {difference:.3g} of the actions' spread, tolerance {self.tolerance})."
                    )
            runs = {run.program: run for chunk in self._chunk_runs() for run in chunk}
            checked = self.policy.model.dtype in (torch.bfloat16, torch.float16)
            for name, module in modules.items():
                check = None
                # The other parts compute in float32 and float64, or under an autocast of their own like the
                # autoencoder of `encode`, so no rerun measures how a compiler may round them otherwise.
                if checked and name in MOE_PARTS:
                    # No float32 rerun: beside the policy, `sample` in float32 needs the float32 copies of its
                    # towers, 38 GB more for the encoder and the action expert and 16 GB for the decoder, more
                    # than an 80 GB GPU has. On the DROID checkpoint, other kernels and matmul settings moved its
                    # outputs, the latents, the actions and the last action velocity, by up to 3.5, 0.24 and 4.6
                    # percent of their largest value, and a correct TensorRT program stayed within 1.5 times that.
                    check = ProgramCheck.measure(module, examples[name], with_float32=False)
                # Torch-TensorRT runs the grouped matrix multiplies of mixture-of-experts layers only with this
                # setting. Without it each such layer stays in PyTorch and splits the program around it.
                options = {GROUPED_MM_KERNEL: True} if grouped_mm_kernel and name in MOE_PARTS else {}
                plugins = (
                    (TOP_K_SUM_MODULE, self._top_k_sum()),
                    (TAKE_ROWS_MODULE, self._take_rows()),
                    (EXPERT_GATE_UP_MODULE, self._expert_gate_up()),
                    (FLOAT8_ROWS_MODULE, self._float8_rows()),
                    (FLOAT8_GROUPED_MM_MODULE, self._float8_grouped_mm()),
                    (FLOAT8_GATE_UP_MODULE, self._float8_gate_up()),
                    (NVFP4_MODULE, self._nvfp4_kernels()),
                )
                operators = tuple(module for module, plugin in plugins if plugin and name in MOE_PARTS)
                if self._autoencoder_kernels() and name == "encode":
                    operators = (*operators, AUTOENCODER_KERNELS_MODULE)
                weight_modules = None
                if bank_inputs and name in MOE_PARTS:
                    weight_modules = tuple(
                        path
                        for path, layer in module.named_modules()
                        if isinstance(layer, praxis_layers.RoutedExperts)
                    )
                elif tensorrt and name == "encode":
                    # TensorRT pads the autoencoder's convolution filters again on each call when they are inputs.
                    weight_modules = ()
                # On CPU the autoencoder computes in float32. Traced with float32 weights, `encode` holds them as
                # float32 constants instead of casting its bfloat16 weights on every call. The traced program shares
                # these weights, which turn back to bfloat16 at the next part, after the worker has saved it.
                float32 = name == "encode" and self.cfg.backend.device == "cpu"
                with in_float32(module) if float32 else contextlib.nullcontext():
                    yield Part(
                        name,
                        module,
                        examples[name],
                        runs[name].inputs,
                        runs[name].outputs,
                        check,
                        options,
                        operators,
                        weight_modules,
                    )

    def _top_k_sum(self) -> praxis_layers.TopKSum | None:
        """The TensorRT plugin of the top-k sum, for TensorRT in bfloat16, the plugin's input dtype."""
        if (
            isinstance(self.cfg.backend, ExecuTorchTensorRTConfig)
            and self.policy.model.dtype == torch.bfloat16
        ):
            return _top_k_sum_plugin()
        return None

    def _take_rows(self) -> praxis_layers.TakeRows | None:
        """The TensorRT plugin of the row gather, for TensorRT in bfloat16, the plugin's input dtype, unless
        `--quantize` gives the experts plugins of their own."""
        tensorrt = isinstance(self.cfg.backend, ExecuTorchTensorRTConfig)
        bfloat16 = self.policy.model.dtype == torch.bfloat16
        return _take_rows_plugin() if tensorrt and bfloat16 and self.cfg.quantize is None else None

    def _expert_gate_up(self) -> praxis_layers.ExpertGateUp | None:
        """The TensorRT plugin of the row gather, gate and up products and SwiGLU, for TensorRT in bfloat16,
        unless `--quantize` gives the experts plugins of their own."""
        tensorrt = isinstance(self.cfg.backend, ExecuTorchTensorRTConfig)
        bfloat16 = self.policy.model.dtype == torch.bfloat16
        return _expert_gate_up_plugin() if tensorrt and bfloat16 and self.cfg.quantize is None else None

    def _float8_rows(self) -> praxis_layers.Float8Rows | None:
        """The TensorRT plugins of the float8 rounding of the experts' rows, for TensorRT in bfloat16 with
        `--quantize=fp8`."""
        if self.cfg.quantize == "fp8" and self.policy.model.dtype == torch.bfloat16:
            return _float8_rows_plugin()
        return None

    def _float8_grouped_mm(self) -> praxis_layers.Float8GroupedMM | None:
        """The TensorRT plugin of the float8 experts' grouped GEMMs, for TensorRT in bfloat16 with
        `--quantize=fp8`."""
        if self.cfg.quantize == "fp8" and self.policy.model.dtype == torch.bfloat16:
            return _float8_grouped_mm_plugin()
        return None

    def _float8_gate_up(self) -> praxis_layers.Float8GateUp | None:
        """The TensorRT plugin of the float8 experts' row gather, gate and up products and SwiGLU, for TensorRT in
        bfloat16 with `--quantize=fp8`."""
        if self.cfg.quantize == "fp8" and self.policy.model.dtype == torch.bfloat16:
            return _float8_gate_up_plugin()
        return None

    def _nvfp4_kernels(self) -> praxis_layers.Nvfp4Kernels | None:
        """The TensorRT plugins of the NVFP4 experts, for TensorRT in bfloat16 with `--quantize=nvfp4`."""
        if self.cfg.quantize == "nvfp4" and self.policy.model.dtype == torch.bfloat16:
            return _nvfp4_plugins()
        return None

    def _autoencoder_kernels(self) -> praxis_vae.AutoencoderKernels | None:
        """The TensorRT plugins of the autoencoder's norm steps and patch averages, for TensorRT."""
        if isinstance(self.cfg.backend, ExecuTorchTensorRTConfig):
            return _autoencoder_kernel_plugins()
        return None

    @contextlib.contextmanager
    def _plain_pytorch(self) -> Iterator[None]:
        """The policy running only operations `torch.export` records: split attention, no custom kernels.

        The flex attention's masks and the custom Triton kernels are not PyTorch operations. The split attention
        runs each run of query rows of a mask over its key ranges, without a mask: a dense mask would make the
        compiler compute every pair of tokens, about twice the work. The masks' runs come from the eager runs of the
        parts before they are traced, so the programs read them as constant slices.
        """
        config = self.policy.config
        backend, config.attention_backend = config.attention_backend, "eager"
        self.policy._apply_attention_backend(self._device)
        praxis_layers.set_flex_attention_mode("split")
        kernels = praxis_layers.custom_kernels_enabled()
        praxis_layers.set_custom_kernels(False)
        praxis_layers.set_top_k_sum(self._top_k_sum())
        praxis_layers.set_take_rows(self._take_rows())
        praxis_layers.set_expert_gate_up(self._expert_gate_up())
        praxis_layers.set_float8_rows(self._float8_rows())
        praxis_layers.set_float8_grouped_mm(self._float8_grouped_mm())
        praxis_layers.set_float8_gate_up(self._float8_gate_up())
        praxis_layers.set_nvfp4_kernels(self._nvfp4_kernels())
        praxis_vae.set_autoencoder_kernels(self._autoencoder_kernels())
        try:
            yield
        finally:
            praxis_layers.set_custom_kernels(kernels)
            praxis_layers.set_top_k_sum(None)
            praxis_layers.set_take_rows(None)
            praxis_layers.set_expert_gate_up(None)
            praxis_layers.set_float8_rows(None)
            praxis_layers.set_float8_grouped_mm(None)
            praxis_layers.set_float8_gate_up(None)
            praxis_layers.set_nvfp4_kernels(None)
            praxis_vae.set_autoencoder_kernels(None)
            config.attention_backend = backend
            self.policy._apply_attention_backend(self._device)

    def plan(self) -> RunPlan:
        """The runs of the first chunk and of every later one, their constants and the kept frames and states."""
        first, later = self._chunk_runs()
        return RunPlan(
            runs=later,
            first_runs=[first],
            constants=self._constants(),
            task_tokens=self._task_tokens(),
            history=dict.fromkeys([*self._cameras, self._state], self._executed + 1),
        )

    def _task_tokens(self) -> TaskTokenData | None:
        """With several known tasks, the table of their texts' rows, and the ids of each task's rows in it."""
        if not self._task_texts:
            return None
        ids, start = {}, 0
        for task, text in self._task_texts.items():
            ids[task] = list(range(start, start + text.shape[1]))
            start += text.shape[1]
        table = torch.cat([text[0] for text in self._task_texts.values()])
        # A bundle reads its table in float32 or bfloat16, so a float16 policy's goes in float32, which holds it exactly.
        if table.dtype != torch.bfloat16:
            table = table.float()
        # The policy strips the task before its tokenizer, so a task with other spacing is the same task.
        return TaskTokenData([["strip"]], None, table, ids, self._task_rows)

    def _passes(self) -> tuple[int, int]:
        """The passes whose video velocities and whose action velocities the sampler combines: 2 with guidance."""
        settings = self.policy.sampler_settings
        return 1 + (settings.cfg_video_scale != 1), 1 + (settings.cfg_scale != 1)

    def _modules(self) -> dict[str, nn.Module]:
        policy, settings = self.policy, self.policy.sampler_settings
        video_passes, action_passes = self._passes()
        modules: dict[str, nn.Module] = {
            "encode": _Encode(policy, self._executed),
            "start": _Start(self._video_shape, self._action_shape),
        }
        for name, chunk in (("sample_first", FIRST_CHUNK), ("sample", LATER_CHUNK)):
            modules[name] = _Sample(
                policy.model,
                [None, *self._texts[1:]] if self._task_texts else self._texts,
                settings.num_steps,
                video_passes,
                settings.cfg_video_scale,
                action_passes,
                settings.cfg_scale,
                chunk,
                settings.action_steps or settings.num_steps,
                masked=any(text.shape[1] < self._task_rows for text in self._task_texts.values()),
            )
        modules["actions_first"] = _Actions(policy, first=True)
        modules["actions"] = _Actions(policy, first=False)
        # The policy's modules are there already; this moves the tables the parts made.
        return {name: module.to(self._device) for name, module in modules.items()}

    def _constants(self) -> dict[str, np.ndarray]:
        """The time of each step and its Euler step, on the sampler's float64 grid, as float32, and the actions' own
        ones if they take more steps, and for each chunk the robot plays, the decoder's rotary table of its
        positions."""
        settings = self.policy.sampler_settings
        constants = {}
        grids = [("", settings.num_steps)]
        if settings.action_steps not in (None, settings.num_steps):
            grids.append(("action_", settings.action_steps))
        for prefix, steps in grids:
            times = window_time_grid(steps, settings.t_shift)
            for i in range(steps):
                constants[f"{prefix}time_{i}"] = np.array([times[i]], dtype=np.float32)
                constants[f"{prefix}step_{i}"] = np.array([times[i + 1] - times[i]], dtype=np.float32)
        if settings.num_steps > 1:
            decoder = self.policy.model.backbone.decoder
            latent_hw = self._video_shape[3], self._video_shape[4]
            for chunk in (FIRST_CHUNK, LATER_CHUNK):
                # On the export's device, where the policy computes the table of the whole window.
                table = decoder.rope_table(self._latents, latent_hw, chunk * self._latents, self._device)
                constants[_decoder_rope(chunk)] = table.cpu().numpy()
        return constants

    def _chunk_runs(self) -> tuple[list[ProgramRun], list[ProgramRun]]:
        """The runs of the first chunk after a reset and of every later one."""
        return self._runs(FIRST_CHUNK, "actions_first"), self._runs(LATER_CHUNK, "actions")

    def _runs(self, played: int, actions: str) -> list[ProgramRun]:
        """The runs of a chunk whose window's chunk `played` the robot plays with the program `actions`."""
        settings = self.policy.sampler_settings
        _, action_passes = self._passes()
        action_velocities = ["action_velocity", "action_velocity_uncond"][:action_passes]
        last = settings.num_steps - 1
        grid = [f"time_{i}" for i in range(settings.num_steps)] + [f"step_{i}" for i in range(last)]
        last_step = f"step_{last}"
        if settings.action_steps not in (None, settings.num_steps):
            grid += [f"action_time_{j}" for j in range(settings.action_steps)]
            grid += [f"action_step_{j}" for j in range(settings.action_steps - 1)]
            last_step = f"action_step_{settings.action_steps - 1}"
        if last:
            grid = [_decoder_rope(played), *grid]
        clean = [CLEAN] if played != FIRST_CHUNK else []
        task = [TASK_EMBEDDINGS, TASK_LENGTH] if self._task_texts else []
        sample = "sample_first" if played == FIRST_CHUNK else "sample"
        runs = [
            ProgramRun("encode", "encode", [*self._cameras, self._state], [ANCHOR, CLEAN, PROPRIO]),
            ProgramRun("start", "start", [NOISE], [VIDEO, ACTIONS]),
            ProgramRun(
                sample,
                sample,
                [ANCHOR, VIDEO, ACTIONS, PROPRIO, *task, *clean, *grid],
                [VIDEO, ACTIONS, *action_velocities],
            ),
        ]
        finish = [ACTIONS, *action_velocities, last_step, self._state]
        return [*runs, ProgramRun("actions", actions, finish, [ACTION])]

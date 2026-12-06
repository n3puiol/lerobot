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

"""Export pi0.5 as a chain of small programs, so that it builds and runs on a board with 8 GB of memory.

One action chunk runs as these programs, which pass their values to each other by name:

::

    embed                the frame and the task's token rows -> the prefix's embeddings and padding mask
    language_model_0..k  3 layers of the language model each -> the next hidden states and their KV cache
    step x10             the KV cache, the noisy actions and a timestep -> the next noisy actions
    actions              the denoised actions -> the actions in robot units

Each part is built with only its own weights in memory. pi0.5 reads the task and the state, as bin numbers,
in its prompt. The bundle turns the task into the embedding rows of its tokens with the policy's own tokenizer
and embedding table (`task_tokens`), so it runs any task. The `embed` program adds the state's tokens after the
task's, from the few embedding rows the state and the end of the prompt can use, so it holds no copy of the
table.
"""

from __future__ import annotations

import abc
import logging
import os
from collections.abc import Iterator
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import torch
from torch import Tensor, nn

from lerobot.bundle import NOISE, TASK_EMBEDDINGS, TASK_LENGTH, ProgramRun, clean, tokenize
from lerobot.export import (
    BFLOAT16_STEPS_TOLERANCE,
    BFLOAT16_TOLERANCE,
    FLOAT32_TOLERANCE,
    ChainRecipe,
    ChunkActions,
    ExecuTorchTensorRTConfig,
    Part,
    RunPlan,
    TaskTokenData,
    TestCase,
    export_task,
    frame_shapes,
    load_processors,
    measure_action_scale,
    preprocessor_renames,
    random_frame,
    refuse_peft_adapter,
    repeated_runs,
    split_absolute_step,
    to_policy_input,
    whole_policy_fits,
)
from lerobot.policies import prepare_observation_for_inference
from lerobot.processor import (
    PolicyProcessorPipeline,
    TokenizerProcessorStep,
    TransitionKey,
    create_transition,
)
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from lerobot.utils.import_utils import _transformers_available

from ..common.export_utils import hold_linear_weights_in_bfloat16
from ..common.openpi_checkpoint import load_checkpoint_modules
from ..common.state_prompt import EXTREME_STATE, compact, uniform_bins
from ..common.vla_utils import make_att_2d_masks, prepare_attention_masks_4d
from ..pi_gemma import PiGemmaRMSNorm
from . import modeling_pi05
from .modeling_pi05 import PI05Policy, PI05Pytorch
from .processor_pi05 import Pi05PrepareStateTokenizerProcessorStep

if TYPE_CHECKING or _transformers_available:
    from transformers import DynamicCache

if TYPE_CHECKING:
    from lerobot.configs import PolicyFeature
    from lerobot.export import ExportConfig

    from ..pi0.configuration_pi0 import PI0Config
    from ..pi0.modeling_pi0 import PI0Policy, PI0Pytorch
    from .configuration_pi05 import PI05Config

logger = logging.getLogger(__name__)

LANGUAGE_MODEL = "model.paligemma_with_expert.paligemma.model.language_model"
EMBED_TOKENS = f"{LANGUAGE_MODEL}.embed_tokens"
# The vision encoder, its projector and the token embeddings; the language model's lm_head is never needed.
EMBED_MODULES = (
    "model.paligemma_with_expert.paligemma.model.vision_tower",
    "model.paligemma_with_expert.paligemma.model.multi_modal_projector",
    EMBED_TOKENS,
)
# The action expert without its lm_head, and the layers around it that `denoise_step` runs.
STEP_MODULES = (
    "model.paligemma_with_expert.gemma_expert.model",
    "model.action_in_proj",
    "model.action_out_proj",
    "model.time_mlp_in",
    "model.time_mlp_out",
)
# The most language model layers whose build fits an 8 GB Jetson Orin Nano beside the rest of the export.
LANGUAGE_LAYERS_PER_PART = 3
# How `Pi05PrepareStateTokenizerProcessorStep` makes the prompt text before the state; `_check_prompt_ops`
# holds it to that.
TASK_PROMPT_OPS = [
    ["strip"],
    ["replace", "_", " "],
    ["replace", "\n", " "],
    ["template", "Task: {task}, State:"],
]
# The text after the state's bin numbers.
PROMPT_END = ";\nAction: "
# Tokens of room for tasks not known at export, when --max_task_tokens is not given.
TASK_TOKEN_MARGIN = 16
# Tasks whose prompt text is compared with the policy's processor at export, beside the known tasks.
EDGE_CASE_TASKS = ("", "!!!", "pick_up_the_cube", "pick up\nthe cube", "  Pick up the cube.  ")
# Random frames whose prompt is compared with the policy's processor at export, beside the test frame.
PROMPT_CHECK_FRAMES = 3


class StatePrompt(nn.Module):
    """The task and the normalized state as pi0.5's prompt, given as the embedding rows of its tokens.

    The task's rows come in, looked up by the bundle. Those of the state's bin numbers and of the end of the
    prompt are the only others a prompt holds, so the module keeps just them. The policy pads its prompt to the
    tokenizer's length and leaves the padding out of attention; this prompt is padded only to the longest one
    with `max_task_tokens` task tokens, which gives the same actions in less time.

    Args:
        pieces (`list[list[int]]`):
            The token ids of the bin numbers -1 to 255, each with the space before it.
        end (`list[int]`):
            The token ids of the end of the prompt, after the state.
        pad_id (`int`):
            The tokenizer's padding token.
        table (`Tensor`):
            The embedding table, which only the rows of these tokens are copied from.
        state_dim (`int`):
            The size of the state.
        max_task_tokens (`int`):
            The most tokens the task's prompt text takes.
    """

    def __init__(
        self,
        pieces: list[list[int]],
        end: list[int],
        pad_id: int,
        table: Tensor,
        state_dim: int,
        max_task_tokens: int,
    ):
        super().__init__()
        width = max(map(len, pieces))
        length = max_task_tokens + state_dim * width + len(end)
        ids = sorted({pad_id, *end, *(i for piece in pieces for i in piece)})
        local = {token: index for index, token in enumerate(ids)}
        # Row i of the rows the prompt draws from is task row i, then come these.
        offset = max_task_tokens
        self.local_ids = ids
        self.pad = offset + local[pad_id]
        device = table.device
        self.register_buffer("rows", table.detach()[torch.tensor(ids, device=device)])
        self.register_buffer("end", torch.tensor([offset + local[i] for i in end], device=device))
        padded = [[offset + local[i] for i in piece] + [self.pad] * (width - len(piece)) for piece in pieces]
        self.register_buffer("pieces", torch.tensor(padded, device=device))
        self.register_buffer("lengths", torch.tensor(list(map(len, pieces)), device=device))
        self.register_buffer("piece_positions", torch.arange(width, device=device))
        self.register_buffer("task_positions", torch.arange(max_task_tokens, device=device))
        self.register_buffer("positions", torch.arange(length, device=device))

    def forward(self, state: Tensor, task_embeddings: Tensor, task_length: Tensor) -> tuple[Tensor, Tensor]:
        """The prompt's token rows `[1, length, width]` and its padding mask `[1, length]`."""
        indices, mask = self.indices(state, task_length)
        rows = torch.cat((task_embeddings.to(self.rows.dtype), self.rows))
        return rows[indices][None], mask[None]

    def indices(self, state: Tensor, task_length: Tensor) -> tuple[Tensor, Tensor]:
        """Which row each position of the prompt takes, and which positions are not padding."""
        # As the policy's processor bins the state: np.digitize against 256 equal bins of [-1, 1].
        bins = uniform_bins(state, 256)
        pieces = self.pieces[bins].flatten()
        valid = (self.piece_positions < self.lengths[bins, None]).flatten()
        tokens = torch.cat((self.task_positions, pieces, self.end))
        valid = torch.cat(
            (self.task_positions < task_length, valid, torch.ones_like(self.end, dtype=torch.bool))
        )
        return compact(tokens, valid, self.positions, self.pad)

    def token_ids(self, state: Tensor, task_ids: list[int]) -> list[int]:
        """The token ids of the prompt's valid positions, as `forward` places their rows."""
        indices, mask = self.indices(state, torch.tensor([len(task_ids)], device=state.device))
        padded = task_ids + [0] * (len(self.task_positions) - len(task_ids))
        ids = torch.tensor(padded + self.local_ids, device=state.device)
        return ids[indices][mask].tolist()


class LookedUpEmbedding(nn.Module):
    """The language model's token embedding, given the rows its token ids pick instead of the ids.

    Its forward is the embedding's own after the table lookup: the scale a Gemma embedding multiplies its rows
    by, in the table's dtype.
    """

    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.dtype = embedding.weight.dtype
        scale = getattr(embedding, "embed_scale", None)
        self.register_buffer("scale", None if scale is None else scale.detach().to(self.dtype))

    def forward(self, rows: Tensor) -> Tensor:
        rows = rows.to(self.dtype)
        return rows if self.scale is None else rows * self.scale


class PI05Embed(nn.Module):
    """The raw frame and the task's rows in, the prefix's embeddings and padding mask out.

    The policy fills a camera the frame does not hold with an image of -1 that it leaves out of attention, and
    puts it after the others. Such a camera adds nothing and shifts no position, so the program leaves it out,
    which gives the same actions without running the vision tower on it.
    """

    def __init__(
        self,
        policy: PI05Policy,
        preprocessor: PolicyProcessorPipeline,
        prompt: StatePrompt,
        frame_names: list[str],
        visual: set[str],
    ):
        super().__init__()
        self.policy = policy
        self.preprocessor = preprocessor
        self.prompt = prompt
        self.frame_names = frame_names
        self.visual = visual

    def forward(self, *inputs: Tensor) -> tuple[Tensor, Tensor]:
        *frame, task_embeddings, task_length = inputs
        batch = self.preprocessor(
            {
                name: to_policy_input(x, name in self.visual)
                for name, x in zip(self.frame_names, frame, strict=True)
            }
        )
        # The language tokens are the embedding rows of the prompt's tokens; see LookedUpEmbedding.
        tokens, masks = self.prompt(batch[OBS_STATE], task_embeddings, task_length)
        # The policy's own image resize and padding, which it exposes under no public name.
        images, img_masks = self.policy._preprocess_images(batch)
        cameras = len(self.visual)
        prefix_embs, prefix_pad_masks, _ = self.policy.model.embed_prefix(
            images[:cameras], img_masks[:cameras], tokens, masks
        )
        return prefix_embs, prefix_pad_masks


class PI05LanguageModelLayers(nn.Module):
    """Some of the language model's layers over the prefix: the hidden states in, the next ones and their KV
    cache out.

    pi0.5's prefix attends both ways inside the prompt, so the mask and positions come from the padding mask
    alone. Full attention over the whole prompt is what SDPA expresses, so the layers use it.
    """

    def __init__(self, model: PI05Pytorch | PI0Pytorch, layers: range):
        super().__init__()
        language_model = model.paligemma_with_expert.paligemma.model.language_model
        language_model.set_attn_implementation("sdpa")
        self.layers = nn.ModuleList(language_model.layers[i] for i in layers)
        self.rotary_emb = language_model.rotary_emb
        self.last = layers.stop == len(language_model.layers)

    def forward(self, hidden_states: Tensor, prefix_pad_masks: Tensor) -> tuple[Tensor, ...]:
        if self.layers[0].self_attn.q_proj.weight.dtype == torch.bfloat16:
            hidden_states = hidden_states.to(torch.bfloat16)
        att_masks = torch.zeros_like(prefix_pad_masks)
        # PyTorch's attention kernels take an additive mask only in the attention's own dtype.
        attention_mask = prepare_attention_masks_4d(
            make_att_2d_masks(prefix_pad_masks, att_masks), dtype=hidden_states.dtype
        )
        position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        cache = DynamicCache()
        for layer in self.layers:
            hidden_states = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                position_embeddings=position_embeddings,
            )
        # Each layer writes its keys and values at its index in the whole model.
        own = [cache.layers[layer.self_attn.layer_idx] for layer in self.layers]
        keys_values = tuple(tensor for layer in own for tensor in (layer.keys, layer.values))
        # The steps read only the KV cache, so the last layer's attention output and MLP would be dead weight.
        return keys_values if self.last else (hidden_states, *keys_values)


class PI05Step(nn.Module):
    """One step of `denoise_step` with its Euler update: the prefix's mask and KV cache, the noisy actions and
    the timestep in, the next noisy actions out.

    The time conditions the action expert only through its adaptive norms, whose scale, shift and gate depend on
    the time alone, and the bundle fixes the schedule. So the step holds them for each of the schedule's
    timesteps, computed once in float32, instead of the time MLP and every norm's projection, which would be
    about a quarter of the weights each step reads. It runs only the schedule's timesteps.

    A few queries read a long cache here, which plain matrix products express, so the expert keeps the eager
    attention `denoise_step` sets.
    """

    def __init__(self, model: PI05Pytorch, timesteps: list[float], dt: float):
        super().__init__()
        self.model = model
        self.dt = dt
        device = model.action_in_proj.weight.device
        self.register_buffer("timesteps", torch.tensor(timesteps, device=device))
        expert = model.paligemma_with_expert.gemma_expert.model
        x_t = torch.zeros(
            len(timesteps),
            model.config.chunk_size,
            model.config.max_action_dim,
            dtype=model.action_in_proj.weight.dtype,
            device=device,
        )
        with torch.no_grad():
            *_, cond = model.embed_suffix(x_t, self.timesteps)

            def scheduled(norm: PiGemmaRMSNorm) -> PiGemmaRMSNorm:
                # Fed the step's one-hot row, the new projection returns that step's modulation exactly.
                table = PiGemmaRMSNorm(norm.dim, norm.eps, cond_dim=len(timesteps)).to(device)
                table.dense.weight.copy_(
                    nn.functional.linear(cond.float(), norm.dense.weight.float(), norm.dense.bias.float()).T
                )
                table.dense.bias.zero_()
                return table

            for layer in expert.layers:
                layer.input_layernorm = scheduled(layer.input_layernorm)
                layer.post_attention_layernorm = scheduled(layer.post_attention_layernorm)
            expert.norm = scheduled(expert.norm)
        del model.time_mlp_in, model.time_mlp_out

    def forward(self, prefix_pad_masks: Tensor, *inputs: Tensor) -> Tensor:
        *cache, x_t, timestep = inputs
        past_key_values = DynamicCache(
            tuple((keys, values, None) for keys, values in zip(cache[::2], cache[1::2], strict=True))
        )
        # The nearest of the schedule's timesteps, so a runtime that rounds the timestep still picks its row.
        distance = (self.timesteps - timestep[:, None]).abs()
        velocity = self.model.denoise_step(
            prefix_pad_masks,
            past_key_values,
            x_t[None],
            timestep,
            (distance == distance.min(-1, keepdim=True).values).float(),
        )
        return x_t + self.dt * velocity[0]


class PaliGemmaChainRecipe(ChainRecipe):
    """A PaliGemma policy with an action expert as a chain of small programs, as pi0 and pi0.5 export.

    It builds the policy on the meta device and loads each part's weights when the part is made, so the trace
    holds one part's weights at a time. The test case's actions are the parts run one after another in PyTorch.
    When the whole policy fits in memory, they are also compared with the policy's own `predict_action_chunk`.
    For a bfloat16 checkpoint whose policy fits in float32, the chain is run again in float32 and that run is
    compared with the float32 policy instead.
    A subclass makes the `embed` program (`_embed`) and the step (`_step`).

    Args:
        cfg (`ExportConfig`):
            The `lerobot-export` configuration.
    """

    # The policy runs ten bfloat16 denoising steps by default (`num_inference_steps`).
    bfloat16_tolerance = BFLOAT16_STEPS_TOLERANCE
    policy_class: type[PI05Policy | PI0Policy]
    # The modules the step runs.
    step_modules: tuple[str, ...]
    # `export_task` always gives one.
    task: str
    # The outputs of `embed`, after the prefix's embeddings and padding mask, that the step also reads.
    step_inputs: tuple[str, ...] = ()

    @classmethod
    def load(cls, cfg: ExportConfig) -> PaliGemmaChainRecipe:
        """The recipe, with no weight loaded yet."""
        return cls(cfg)

    def __init__(self, cfg: ExportConfig) -> None:
        from transformers.utils import cached_file

        policy_config = cast("PI05Config | PI0Config", cfg.policy)
        refuse_peft_adapter(policy_config, self.policy_name)
        self.cfg = cfg
        self._device = torch.device(cfg.backend.device)
        policy_config.device = cfg.backend.device
        # A checkpoint can save torch.compile on; the export traces the policy's own code and compiles it
        # with its backend.
        policy_config.compile_model = False
        self._policy_config = policy_config
        self._model_file = Path(
            cached_file(
                policy_config.pretrained_path, "model.safetensors", revision=policy_config.pretrained_revision
            )
        )
        if not os.path.isdir(str(policy_config.pretrained_path)):
            # Every later read, such as the float32 check's, takes this commit: a branch that moves during the
            # export cannot mix two versions of the policy.
            policy_config.pretrained_revision = self._model_file.parent.name
        # The policy without weights checks that it can run one chunk from the current frame.
        try:
            self._steps = self._load().chunk_inference_spec().execution_steps
        except ValueError as error:
            raise ValueError(f"This {policy_config.type} checkpoint cannot be exported: {error}") from error
        self.preprocessor, self.postprocessor = load_processors(policy_config)
        bfloat16 = policy_config.dtype == torch.bfloat16
        self._set_tolerances(cfg, self.bfloat16_tolerance if bfloat16 else FLOAT32_TOLERANCE)
        # The chain against the whole policy is PyTorch against PyTorch, so --tolerance, which allows for the
        # compiler, does not loosen it. Their attention kernels and the order of their sums still differ: in
        # bfloat16 that moved pi0.5's actions by up to 0.03 on random frames and LIBERO's test frame. In
        # float32 they moved pi0's by up to 2.2e-5 on 8 random frames, and the smallest structural error tried
        # by 4.5e-3, so 1e-4 sits between the two.
        self.policy_tolerance = BFLOAT16_TOLERANCE if policy_config.dtype == torch.bfloat16 else 1e-4
        self._read_features(policy_config)
        renames = preprocessor_renames(self.preprocessor)
        self._state_name = next(name for name in self._features if renames.get(name, name) == OBS_STATE)
        self.task = export_task(cfg, self._metadata, self.policy_name)
        self._frame = random_frame(self._features, self._generator)
        self._noise = torch.randn(
            policy_config.chunk_size, policy_config.max_action_dim, generator=self._generator
        )
        self._dt = -1.0 / policy_config.num_inference_steps
        # The schedule of `euler_integrate`.
        self._timesteps = [1.0 + step * self._dt for step in range(policy_config.num_inference_steps)]
        self._runs: list[ProgramRun] = []
        self._constants: dict[str, np.ndarray] = {}
        self._actions: np.ndarray | None = None

    def parts(self) -> Iterator[Part]:
        """The chain's parts, each run in PyTorch to make the next part's inputs, one in memory at a time."""
        config = self._policy_config
        frame_names = list(self._features)
        frame = tuple(torch.from_numpy(x).to(self._device) for x in self._frame.values())

        policy = self._load(*EMBED_MODULES)
        vlm = policy.model.paligemma_with_expert.paligemma.model
        if config.dtype == torch.bfloat16 and self._device.type == "cuda":
            # The policy runs its float32 vision tower under bfloat16 autocast on a GPU (`_vision_autocast`).
            hold_linear_weights_in_bfloat16(vlm.vision_tower)
            hold_linear_weights_in_bfloat16(vlm.multi_modal_projector)
        language_model = vlm.language_model
        embedding = language_model.embed_tokens
        embed, task_inputs, task_names = self._embed(policy, embedding.weight, frame_names)
        # The program holds only the rows of the table it reads, so it drops the table.
        language_model.embed_tokens = LookedUpEmbedding(embedding)
        del embedding
        inputs = (*frame, *task_inputs)
        with torch.no_grad():
            hidden, prefix_pad_masks, *step_extra = embed(*inputs)
        names = [*frame_names, *task_names]
        yield self._part(
            "embed", embed, inputs, names, ["prefix_embs", "prefix_pad_masks", *self.step_inputs]
        )
        del policy, vlm, language_model, embed, inputs, task_inputs

        hidden_name = "prefix_embs"
        cache: dict[str, Tensor] = {}
        depth = self._depth()
        for group, first in enumerate(range(0, depth, LANGUAGE_LAYERS_PER_PART)):
            layers = range(first, min(first + LANGUAGE_LAYERS_PER_PART, depth))
            module = PI05LanguageModelLayers(
                self._load(*(f"{LANGUAGE_MODEL}.layers.{i}" for i in layers)).model, layers
            )
            layer_inputs = (hidden, prefix_pad_masks)
            with torch.no_grad():
                outputs = module(*layer_inputs)
            cache_names = [f"past_{kind}_{i}" for i in layers for kind in ("key", "value")]
            output_names = cache_names if module.last else [f"language_hidden_{group}", *cache_names]
            if not module.last:
                hidden, *outputs = outputs
            cache.update(zip(cache_names, outputs, strict=True))
            yield self._part(
                f"language_model_{group}",
                module,
                layer_inputs,
                [hidden_name, "prefix_pad_masks"],
                output_names,
            )
            del module, layer_inputs, outputs
            hidden_name = output_names[0]

        step = self._step(self._load(*self.step_modules).model)
        cache_inputs = (prefix_pad_masks, *step_extra, *cache.values())
        cache_names = ["prefix_pad_masks", *self.step_inputs, *cache]
        noise = self._noise.to(self._device)
        x_t = noise
        with torch.no_grad():
            for timestep in self._timesteps:
                x_t = step(*cache_inputs, x_t, torch.tensor([timestep], device=self._device))
        step_inputs = (*cache_inputs, noise, torch.tensor(self._timesteps[:1], device=self._device))
        step_names = [*cache_names, "x", "timestep"]
        # The expert's query heads then read its one key and value head without copies, which TensorRT runs faster.
        tensorrt = isinstance(self.cfg.backend, ExecuTorchTensorRTConfig)
        options = {"fold_shared_kv_attention": True} if tensorrt else {}
        yield Part("step", step, step_inputs, step_names, ["x"], compile_options=options)
        step_constants = [{"timestep": np.array([t], np.float32)} for t in self._timesteps]
        step_runs, self._constants = repeated_runs(
            "step", step_names, ["x"], step_constants, start={"x": NOISE}
        )
        self._runs += step_runs
        del step, step_inputs, cache, cache_inputs, step_extra

        actions = ChunkActions(
            self.postprocessor,
            self._steps,
            cast("dict[str, PolicyFeature]", config.output_features)[ACTION].shape[0],
        )
        state = torch.from_numpy(self._frame[self._state_name]).to(self._device)
        action_inputs: tuple[Tensor, ...] = (x_t, state)
        action_names = ["x", self._state_name]
        if not actions.reads_state:
            # A program takes only the inputs it reads.
            action_inputs, action_names = action_inputs[:1], action_names[:1]
        with torch.no_grad():
            self._actions = actions(*action_inputs).cpu().numpy()
        yield self._part("actions", actions, action_inputs, action_names, [ACTION])

    def test_case(self) -> TestCase:
        """The random frame and noise, and the actions the parts compute for them in PyTorch."""
        if self._actions is None:
            raise RuntimeError("The test case is made by `parts`, which has not run yet.")
        if not np.isfinite(self._actions).all():
            raise ValueError(
                "The chained parts compute actions that are not finite, so they cannot be checked."
            )
        width = self._actions.shape[-1]
        postprocessor, _ = split_absolute_step(self.postprocessor, width)
        action_scale = measure_action_scale(
            lambda value: postprocessor(torch.full((1, 1, width), value, device=self._device))[0, 0]
        )
        case = TestCase(self._frame, self._noise.numpy(), self._actions, action_scale)
        if self._policy_config.dtype == torch.bfloat16 and whole_policy_fits(
            self._model_file, self._device, self.policy_name, float32=True
        ):
            # In bfloat16, rounding moves the chain and the policy apart as much as a structural error does.
            recipe = self._float32_recipe()
            for _ in recipe.parts():
                pass
            recipe.test_case()
        else:
            self._check_against_policy(case)
        return case

    @abc.abstractmethod
    def _embed(
        self, policy: PI05Policy | PI0Policy, table: Tensor, frame_names: list[str]
    ) -> tuple[nn.Module, tuple[Tensor, ...], list[str]]:
        """The `embed` program, built from `policy` before the program drops the embedding `table`, and the
        inputs, with their names, it takes after the frame."""

    @abc.abstractmethod
    def _step(self, model: PI05Pytorch | PI0Pytorch) -> nn.Module:
        """The denoising step, from the model with only the step's weights loaded."""

    def _depth(self) -> int:
        """How many layers the language model has."""
        return modeling_pi05.get_gemma_config(self._policy_config.paligemma_variant).depth

    def _float32_recipe(self) -> PaliGemmaChainRecipe:
        """This recipe with the checkpoint in float32, on the same test frame and noise."""
        policy_config = copy(self._policy_config)
        policy_config.dtype = torch.float32
        cfg = copy(self.cfg)
        cfg.policy = policy_config
        recipe = type(self)(cfg)
        recipe._frame, recipe._noise = self._frame, self._noise
        return recipe

    def _load(self, *modules: str) -> PI05Policy | PI0Policy:
        """The policy with only `modules`' weights read from the checkpoint; every other module is None."""
        return load_checkpoint_modules(
            self.policy_class, str(self._model_file), self._policy_config, list(modules)
        )

    def _policy_actions(self, case: TestCase) -> np.ndarray | None:
        """The whole policy's actions for the test case, when the policy fits in memory."""
        if not whole_policy_fits(self._model_file, self._device, self.policy_name):
            return None
        if self._policy_config.dtype == torch.bfloat16:
            logger.warning(
                "Comparing the chained parts with the whole %s policy in bfloat16 instead, where rounding "
                "hides small structural errors.",
                self.policy_name,
            )
        with torch.device(self._device):
            policy = self.policy_class.from_pretrained(
                str(self._policy_config.pretrained_path),
                config=self._policy_config,
                revision=self._policy_config.pretrained_revision,
            ).eval()
        self.preprocessor.reset()
        self.postprocessor.reset()
        observation = prepare_observation_for_inference(dict(case.frame), self._device, self.task)
        with torch.no_grad():
            batch = self.preprocessor(observation)
            noise = torch.from_numpy(case.noise).to(self._device)[None]
            predicted = policy.predict_action_chunk(batch, noise=noise)[:, : self._steps]
            expected = self.postprocessor(predicted)[0].float().cpu().numpy()
        del policy
        return expected


class PI05ExportRecipe(PaliGemmaChainRecipe):
    """pi0.5 as a chain of small programs that runs any task: see this module's documentation.

    Args:
        cfg (`ExportConfig`):
            The `lerobot-export` configuration.
    """

    policy_class = PI05Policy
    policy_name = "pi0.5"
    step_modules = STEP_MODULES
    text_steps = (Pi05PrepareStateTokenizerProcessorStep, TokenizerProcessorStep)

    def __init__(self, cfg: ExportConfig) -> None:
        from transformers.utils import cached_file

        super().__init__(cfg)
        self._state_dim = frame_shapes(self._features)[self._state_name][0]
        # A dataset without episodes has no tasks.
        tasks = None if self._metadata is None else self._metadata.tasks
        dataset_tasks = [] if tasks is None else [str(t) for t in tasks.index]
        known_tasks = list(dict.fromkeys([self.task, *dataset_tasks, *cfg.known_tasks]))
        # The policy's processor makes a prompt for an empty dataset task too, so only the exported one counts.
        if not clean(TASK_PROMPT_OPS[:-1], self.task).strip():
            raise ValueError(
                f"The task {self.task!r} is empty once cleaned, so pi0.5's prompt holds no task."
            )

        self._tokenizer_step = self.preprocessor.get_steps(TokenizerProcessorStep)[0]
        if self._tokenizer_step.tokenizer_name is None:
            raise ValueError(
                "pi0.5's tokenizer step names no tokenizer, so its tokenizer file cannot be copied."
            )
        self._tokenizer_file = Path(cached_file(self._tokenizer_step.tokenizer_name, "tokenizer.json"))
        self._check_prompt_ops(known_tasks)
        ids = tokenize(self._tokenizer_file, [clean(TASK_PROMPT_OPS, task) for task in known_tasks])
        self._known_tasks = dict(zip(known_tasks, ids, strict=True))
        tokenizer = self._tokenizer_step.input_tokenizer
        self._pieces = [tokenizer.encode(f" {value}", add_special_tokens=False) for value in range(-1, 256)]
        self._end = tokenizer.encode(PROMPT_END, add_special_tokens=False)
        # The longest task prompt that leaves room for the widest state and the end of the prompt.
        window = (
            self._tokenizer_step.max_length - self._state_dim * max(map(len, self._pieces)) - len(self._end)
        )
        longest = max(map(len, ids))
        self._max_tokens = (
            cfg.max_task_tokens
            if cfg.max_task_tokens is not None
            else min(window, longest + TASK_TOKEN_MARGIN)
        )
        if not 0 < self._max_tokens <= window:
            raise ValueError(f"The task prompt must fit in the policy's prompt: at most {window} tokens.")
        self._task_ids = self._known_tasks[self.task]
        limit = "of --max_task_tokens" if cfg.max_task_tokens is not None else "the policy's prompt leaves"
        if len(self._task_ids) > self._max_tokens:
            raise ValueError(
                f"The task {self.task!r} is {len(self._task_ids)} tokens long, more than the "
                f"{self._max_tokens} {limit}."
            )
        too_long = [task for task, task_ids in self._known_tasks.items() if len(task_ids) > self._max_tokens]
        # A dataset task that does not fit is left out, but one the exporter named is refused.
        if named := [task for task in too_long if task in cfg.known_tasks]:
            raise ValueError(
                f"The known tasks {named} are longer than the {self._max_tokens} tokens {limit}."
            )
        if too_long:
            logger.warning(
                "Left out these known tasks, which are longer than %d tokens and which the bundle refuses: %s",
                self._max_tokens,
                too_long,
            )
            for task in too_long:
                del self._known_tasks[task]

    def plan(self) -> RunPlan:
        """The parts in order with the step run once per timestep, the timesteps, and the task's tokens."""
        # The bundle writes the table from the CPU, so it is read there, without a copy on the device.
        config = copy(self._policy_config)
        config.device = "cpu"
        policy = load_checkpoint_modules(PI05Policy, str(self._model_file), config, [EMBED_TOKENS])
        table = policy.model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight.detach()
        del policy
        return replace(
            super().plan(),
            task_tokens=TaskTokenData(
                TASK_PROMPT_OPS, self._tokenizer_file, table, self._known_tasks, self._max_tokens
            ),
        )

    def _embed(
        self, policy: PI05Policy | PI0Policy, table: Tensor, frame_names: list[str]
    ) -> tuple[nn.Module, tuple[Tensor, ...], list[str]]:
        """The frame and the task's rows in; the bundle looks the task's rows up in the full table."""
        pad_id = self._tokenizer_step.input_tokenizer.pad_token_id
        prompt = StatePrompt(self._pieces, self._end, pad_id, table, self._state_dim, self._max_tokens)
        embed = PI05Embed(
            cast(PI05Policy, policy), self._tensor_preprocessor(), prompt, frame_names, self._visual
        )
        self._check_prompt(embed)
        return embed, self._task_inputs(self._task_ids, table), [TASK_EMBEDDINGS, TASK_LENGTH]

    def _step(self, model: PI05Pytorch | PI0Pytorch) -> nn.Module:
        return PI05Step(cast(PI05Pytorch, model), self._timesteps, self._dt)

    def _task_inputs(self, ids: list[int], table: Tensor) -> tuple[Tensor, Tensor]:
        """What the bundle gives the programs for a task: its prompt's embedding rows, padded, and their count."""
        rows = torch.zeros(self._max_tokens, table.shape[1], device=self._device)
        rows[: len(ids)] = table.detach()[torch.tensor(ids, device=table.device)].float()
        return rows, torch.tensor([len(ids)], device=self._device)

    def _check_prompt_ops(self, tasks: list[str]) -> None:
        """Refuse prompt ops that make another prompt text than the policy's processor, for any task tried.

        The processor's prompt for a task is the ops' text, then the state and the end of the prompt, which do
        not depend on the task.
        """
        step = self.preprocessor.get_steps(Pi05PrepareStateTokenizerProcessorStep)[0]
        state = torch.zeros(1, self._state_dim)

        def processor_text(task: str) -> str:
            transition = create_transition(
                observation={OBS_STATE: state}, complementary_data={step.task_key: [task]}
            )
            return cast(dict, step(transition)[TransitionKey.COMPLEMENTARY_DATA])[step.task_key][0]

        tail = processor_text("").removeprefix(clean(TASK_PROMPT_OPS, ""))
        for task in [*tasks, *EDGE_CASE_TASKS]:
            if processor_text(task) != clean(TASK_PROMPT_OPS, task) + tail:
                raise ValueError(
                    f"pi0.5's processor makes the prompt {processor_text(task)!r} of the task {task!r}, but the "
                    f"bundle would make {clean(TASK_PROMPT_OPS, task) + tail!r}."
                )

    def _check_prompt(self, embed: PI05Embed) -> None:
        """Refuse a prompt that the program builds with other token ids than the policy's processor.

        StatePrompt assumes the tokenizer splits each bin number the same inside the prompt as alone. This
        compares the two on the test frame, a few random frames, and states beyond the first and last bins.
        """
        frames = [
            self._frame,
            *(random_frame(self._features, self._generator) for _ in range(PROMPT_CHECK_FRAMES)),
        ]
        for value in (-EXTREME_STATE, EXTREME_STATE):
            extreme = dict(self._frame)
            extreme[self._state_name] = np.full_like(self._frame[self._state_name], value)
            frames.append(extreme)
        for frame in frames:
            observation = prepare_observation_for_inference(dict(frame), self._device, self.task)
            with torch.no_grad():
                batch = self.preprocessor(observation)
                normalized = embed.preprocessor(
                    {
                        name: to_policy_input(torch.from_numpy(x).to(self._device), name in self._visual)
                        for name, x in frame.items()
                    }
                )[OBS_STATE]
            mask = batch[OBS_LANGUAGE_ATTENTION_MASK][0].bool()
            expected = batch[OBS_LANGUAGE_TOKENS][0][mask].tolist()
            actual = embed.prompt.token_ids(normalized, self._task_ids)
            if actual != expected:
                raise ValueError(
                    "The exported prompt holds other tokens than pi0.5's processor makes for the state "
                    f"{frame[self._state_name].tolist()}: {actual} instead of {expected}. This tokenizer splits "
                    "the state's numbers differently inside the prompt, so pi0.5 cannot be exported this way."
                )
        self.preprocessor.reset()

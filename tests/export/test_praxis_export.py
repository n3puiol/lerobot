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

"""Praxis-1's export recipe: what it refuses to export, its bundle, and the check of its parts."""

import dataclasses
import functools
import json
import logging
import sys
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.numpy import load_file

from lerobot.bundle.engine import BundleEngine
from lerobot.bundle.manifest import NOISE, TASK_EMBEDDINGS, TASK_LENGTH, TEST_CASE, TOKENIZER, Bundle
from lerobot.export import recipe as export_recipe, worker
from lerobot.export.backends.executorch_cuda import ExecuTorchCUDAConfig
from lerobot.export.backends.executorch_tensorrt import ExecuTorchTensorRTConfig
from lerobot.policies.praxis import export_autoencoder_kernels, export_praxis
from lerobot.policies.praxis.export_praxis import PraxisExportRecipe
from lerobot.policies.praxis.praxis_core import layers as praxis_layers, vae as praxis_vae
from lerobot.policies.praxis.praxis_core.vae import Autoencoder
from lerobot.scripts import lerobot_export
from lerobot.scripts.lerobot_export import export
from lerobot.utils.constants import ACTION
from tests.export import (
    tiny_praxis,
    torch_backend,  # noqa: F401  # registers torch_test for the in-process trace step
)
from tests.export.plugins import use_plugins
from tests.export.recipe_config import export_config
from tests.export.torch_backend import TorchTestBackend
from tests.policies.praxis.tiny_model import (
    TEXT_DIM,
    tiny_bimanual_praxis_config,
    tiny_lerobot_config,
    tiny_so101_lerobot_config,
)


@pytest.fixture
def torch_tensorrt_with_every_setting(monkeypatch):
    """Answer for Torch-TensorRT the one question the parts ask it, whether its compiler has a setting, so the
    tests of the TensorRT parts run where it is not installed."""
    monkeypatch.setattr(export_praxis, "torch_tensorrt_has_setting", lambda name: True)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (tiny_lerobot_config(max_context_chunks=2), "max_context_chunks=1"),
        (tiny_lerobot_config(n_action_steps=12), "n_action_steps=24"),
        (tiny_so101_lerobot_config(), "embodiment='so101'"),
    ],
)
def test_export_refuses_what_it_does_not_run(monkeypatch, config, message):
    with pytest.raises(ValueError, match=message):
        PraxisExportRecipe(SimpleNamespace(config=config), None, None, None)

    def load_policy(cfg):
        raise AssertionError("loaded the policy")

    monkeypatch.setattr(export_recipe, "load_policy", load_policy)
    with pytest.raises(ValueError, match=message):
        PraxisExportRecipe.load(SimpleNamespace(policy=config))


def use_fake_torch_tensorrt(
    monkeypatch, *settings, kernels=("triton_op",), converters=(torch.ops.aten.sort.stable,)
):
    """Replace Torch-TensorRT by a release whose compiler has only the settings `settings` and the converters of
    `converters`, and whose `torch_tensorrt.kernels` has only the functions `kernels`."""
    module = types.ModuleType("torch_tensorrt")
    module.__version__ = "2.15.0"
    module.kernels = SimpleNamespace(**{name: lambda *args, **kwargs: None for name in kernels})
    dynamo = types.ModuleType("torch_tensorrt.dynamo")
    dynamo.CompilationSettings = dataclasses.make_dataclass(
        "CompilationSettings", [(s, bool) for s in settings]
    )
    dynamo.conversion = types.ModuleType("torch_tensorrt.dynamo.conversion")
    dynamo.conversion.DYNAMO_CONVERTERS = set(converters)
    module.dynamo = dynamo
    monkeypatch.setitem(sys.modules, "torch_tensorrt", module)
    monkeypatch.setitem(sys.modules, "torch_tensorrt.dynamo", dynamo)
    monkeypatch.setitem(sys.modules, "torch_tensorrt.dynamo.conversion", dynamo.conversion)


class LoadedPolicyError(Exception):
    pass


@pytest.mark.parametrize(
    ("backend", "settings", "refusal"),
    [
        (ExecuTorchTensorRTConfig(), None, (ImportError, r"pip install .*torch_tensorrt\[executorch\]")),
        (ExecuTorchCUDAConfig(), ["workspace_size"], None),
    ],
    ids=["no_tensorrt", "cuda"],
)
def test_export_asks_for_torch_tensorrt_before_any_weight_loads(monkeypatch, backend, settings, refusal):
    """Only a missing Torch-TensorRT stops it; an older one exports, slower."""
    if settings is None:
        monkeypatch.setitem(sys.modules, "torch_tensorrt", None)
    else:
        use_fake_torch_tensorrt(monkeypatch, *settings)

    def load_policy(cfg):
        raise LoadedPolicyError

    monkeypatch.setattr(export_recipe, "load_policy", load_policy)
    cfg = SimpleNamespace(policy=tiny_lerobot_config(), backend=backend, quantize=None, max_task_tokens=None)
    error, match = refusal or (LoadedPolicyError, None)
    with pytest.raises(error, match=match):
        PraxisExportRecipe.load(cfg)


@pytest.mark.parametrize(
    ("settings", "converters", "quantize", "said"),
    [
        (("grouped_mm_kernel",), (torch.ops.aten.sort.stable,), None, None),
        ((), (torch.ops.aten.sort.stable,), None, "#5021"),
        ((), (torch.ops.aten.sort.stable,), "fp8", None),
        (("grouped_mm_kernel",), (), "fp8", "#5020"),
        ((), (), None, "#5020 and #5021"),
    ],
    ids=["both", "no_grouped_mm_kernel", "no_grouped_mm_kernel_in_float8", "no_stable_sort", "neither"],
)
def test_export_says_when_its_torch_tensorrt_splits_the_mixture_of_experts_layers(
    monkeypatch, caplog, settings, converters, quantize, said
):
    """Torch-TensorRT 2.15.0 converts no stable sort and has no grouped_mm_kernel; the float8 experts need only
    the sort, since they run in plugins."""
    use_fake_torch_tensorrt(monkeypatch, "workspace_size", *settings, converters=converters)

    def load_policy(cfg):
        raise LoadedPolicyError

    monkeypatch.setattr(export_recipe, "load_policy", load_policy)
    cfg = SimpleNamespace(
        policy=tiny_lerobot_config(dtype=None),
        backend=ExecuTorchTensorRTConfig(),
        quantize=quantize,
        max_task_tokens=None,
    )
    with caplog.at_level("WARNING", logger=export_praxis.__name__), pytest.raises(LoadedPolicyError):
        PraxisExportRecipe.load(cfg)
    if said is None:
        assert "lacks" not in caplog.text
    else:
        assert f"lacks pytorch/TensorRT{said} (not merged yet)" in caplog.text


@pytest.mark.parametrize("kernels", [("triton_op",), ()], ids=["with_triton_op", "without_triton_op"])
def test_export_says_when_its_torch_tensorrt_cannot_make_the_top_k_sum_plugin(monkeypatch, caplog, kernels):
    """Without it, the export keeps the PyTorch top-k sum, which TensorRT runs slower."""
    use_fake_torch_tensorrt(monkeypatch, "workspace_size", "grouped_mm_kernel", kernels=kernels)

    def load_policy(cfg):
        raise LoadedPolicyError

    monkeypatch.setattr(export_recipe, "load_policy", load_policy)
    cfg = SimpleNamespace(
        policy=tiny_lerobot_config(), backend=ExecuTorchTensorRTConfig(), quantize=None, max_task_tokens=None
    )
    with caplog.at_level(logging.WARNING, logger=export_praxis.__name__), pytest.raises(LoadedPolicyError):
        PraxisExportRecipe.load(cfg)
    warned = "2.15.0 has no torch_tensorrt.kernels.triton_op (pytorch/TensorRT#4435" in caplog.text
    assert warned == (not kernels)


def use_test_backend_as_tensorrt(monkeypatch):
    """Export with the test backend standing in for TensorRT, every step in this process."""
    compile = TorchTestBackend.compile

    def run_step_in_this_process(work, name, request):
        # Through JSON, as between processes.
        return json.loads(json.dumps(worker.STEPS[request["step"]](json.loads(json.dumps(request)))))

    # TensorRT's compile takes the parts' compile options, which the test backend has no use for.
    monkeypatch.setattr(
        TorchTestBackend, "compile", lambda self, program, path, **options: compile(self, program, path)
    )
    monkeypatch.setattr(export_praxis, "ExecuTorchTensorRTConfig", TorchTestBackend)
    monkeypatch.setattr(export_praxis, "_check_torch_tensorrt", lambda cfg: None)
    monkeypatch.setattr(export_praxis, "torch_tensorrt_has_setting", lambda name: True)
    monkeypatch.setattr(lerobot_export, "_run_step", run_step_in_this_process)
    monkeypatch.setattr(worker, "set_log_level", lambda level: None)


def test_the_compile_options_of_sample_reach_only_its_program(tmp_path, monkeypatch):
    """Through the trace and compile steps of an export, with the test backend standing in for TensorRT."""
    tiny_praxis.save_checkpoint(tmp_path / "checkpoint")
    tiny_praxis.use_tiny_praxis(monkeypatch)
    use_plugins(monkeypatch, "torch_backend")
    compile, seen = TorchTestBackend.compile, {}

    def compile_and_record(self, program, path, **options):
        seen[path.stem] = options
        return compile(self, program, path)

    use_test_backend_as_tensorrt(monkeypatch)
    monkeypatch.setattr(TorchTestBackend, "compile", compile_and_record)
    export(
        [
            "--backend.type=torch_test",
            f"--policy.path={tmp_path / 'checkpoint'}",
            f"--output_dir={tmp_path / 'bundle'}",
            f"--task={tiny_praxis.TASK}",
        ]
    )
    moe = {"compile_options": {"grouped_mm_kernel": True}}
    assert seen == {
        name: moe if name in export_praxis.MOE_PARTS else {}
        for name in ("encode", "start", "sample_first", "sample", "actions", "actions_first")
    }


def _without_antialias() -> dict:
    """A bimanual checkpoint trained without antialias, with views that the antialiased fit rule cannot tile."""
    model_config = tiny_bimanual_praxis_config()
    model_config["video"]["antialias"] = False
    return {"model_config": model_config, "image_shape": (3, 40, 96)}


@pytest.mark.parametrize(
    ("bimanual", "overrides"),
    [(False, {}), (True, {}), (True, _without_antialias())],
    ids=["single_arm", "bimanual", "bimanual_without_antialias"],
)
def test_bundle_plays_the_policys_first_chunks(tmp_path, monkeypatch, bimanual, overrides):
    """The export replays the bundle's test case, three chunks from a reset."""
    tiny_praxis.save_checkpoint(tmp_path / "checkpoint", bimanual=bimanual, **overrides)
    use_plugins(monkeypatch, "torch_backend", "tiny_praxis")
    export(
        [
            "--backend.type=torch_test",
            f"--policy.path={tmp_path / 'checkpoint'}",
            f"--output_dir={tmp_path / 'bundle'}",
            f"--task={tiny_praxis.TASK}",
        ]
    )
    manifest = Bundle.read(tmp_path / "bundle").manifest
    assert sorted(manifest.programs) == [
        "actions",
        "actions_first",
        "encode",
        "sample",
        "sample_first",
        "start",
    ]
    assert [run.program for run in manifest.first_runs[0]] == [
        "encode",
        "start",
        "sample_first",
        "actions_first",
    ]
    assert [run.program for run in manifest.runs] == ["encode", "start", "sample", "actions"]
    assert set(manifest.history.values()) == {22}
    assert manifest.task == tiny_praxis.TASK


def make_recipe(path, monkeypatch, known_tasks=(), **overrides) -> PraxisExportRecipe:
    """The recipe for the tiny checkpoint saved into `path`, with `overrides` of its config."""
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.praxis.modeling_praxis import PraxisPolicy

    tiny_praxis.save_checkpoint(path, **overrides)
    tiny_praxis.use_tiny_praxis(monkeypatch)
    config = PreTrainedConfig.from_pretrained(path)
    policy = PraxisPolicy.from_pretrained(path, config=config).eval()
    preprocessor, postprocessor = make_pre_post_processors(config, pretrained_path=str(path))
    cfg = export_config(
        tiny_praxis.TASK, quantize=None, weights_as_inputs=False, known_tasks=list(known_tasks)
    )
    return PraxisExportRecipe(policy, preprocessor, postprocessor, cfg)


# 3 words, where the exported task has 5: the fake text encoder gives it 2 rows, and the exported task 4.
OTHER_TASK = "open the drawer"


def test_known_tasks_of_other_lengths_each_play_the_policy_actions(tmp_path, monkeypatch, caplog):
    """With other known tasks the sample programs take the task's rows, padded to the longest task, and its
    length. `parts` plays the policy's actions for the exported task and for the known task with the most
    padding."""
    # 4 words, so 3 rows. Listed first and longer than OTHER_TASK, so only the pick of the most padding checks
    # OTHER_TASK.
    longer = "open the top drawer"
    recipe = make_recipe(
        tmp_path / "checkpoint", monkeypatch, known_tasks=[longer, OTHER_TASK, tiny_praxis.TASK]
    )
    with caplog.at_level(logging.INFO):
        parts = {part.name: part for part in recipe.parts()}
    checked = [
        record.args[1] for record in caplog.records if record.msg.startswith("Parts against the policy")
    ]
    assert checked == [tiny_praxis.TASK, tiny_praxis.TASK, OTHER_TASK]
    tokens = recipe.plan().task_tokens
    assert tokens is not None and tokens.tokenizer is None and tokens.prompt_ops == [["strip"]]
    assert tokens.known_tasks == {tiny_praxis.TASK: [0, 1, 2, 3], longer: [4, 5, 6], OTHER_TASK: [7, 8]}
    assert tokens.max_tokens == 4 and tokens.embeddings.shape == (9, TEXT_DIM)
    for name in ("sample_first", "sample"):
        assert parts[name].inputs[4:6] == [TASK_EMBEDDINGS, TASK_LENGTH]
        assert parts[name].module.text is None and parts[name].module.masked
    # The exported task's rows come from the policy's session; the other task's are `_encoded_task`'s own.
    first_tick = {name: frames[0] for name, frames in recipe._case.frame.items()}
    exported = tokens.embeddings[tokens.known_tasks[tiny_praxis.TASK]]
    torch.testing.assert_close(exported, recipe._encoded_task(first_tick, tiny_praxis.TASK)[0])


def test_known_tasks_with_other_spacing_are_one_task(tmp_path, monkeypatch):
    """The policy strips a task before it encodes it, so the table holds the rows of each task once."""
    known_tasks = [f"{tiny_praxis.TASK} ", OTHER_TASK, f" {OTHER_TASK}"]
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, known_tasks=known_tasks)
    tokens = recipe.plan().task_tokens
    assert tokens is not None and tokens.known_tasks == {tiny_praxis.TASK: [0, 1, 2, 3], OTHER_TASK: [4, 5]}


def test_known_tasks_take_no_task_token_budget(monkeypatch):
    """The bundle runs only the tasks known at export, each padded to the longest, so a budget adds only padding.
    The recipe refuses one before any weight loads."""
    _refuse_loading(monkeypatch)
    cfg = SimpleNamespace(
        policy=tiny_lerobot_config(), backend=ExecuTorchCUDAConfig(), quantize=None, max_task_tokens=8
    )
    with pytest.raises(
        ValueError, match="--max_task_tokens applies only to a policy whose bundle takes any task"
    ):
        PraxisExportRecipe.load(cfg)


def test_a_float16_policy_keeps_its_known_tasks_in_float32(tmp_path, monkeypatch):
    """A bundle reads its table of task rows in float32 or bfloat16, so a float16 policy's table is float32, which
    holds the rows exactly."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, known_tasks=[OTHER_TASK], dtype=torch.float16)
    tokens = recipe.plan().task_tokens
    assert tokens is not None and tokens.embeddings.dtype == torch.float32
    rows = tokens.embeddings[tokens.known_tasks[OTHER_TASK]]
    assert torch.equal(rows, recipe._task_texts[OTHER_TASK][0].float())


def test_the_bundle_runs_any_known_task_and_refuses_others(tmp_path, monkeypatch):
    """After `set_task`, every chunk of the bundle plays the new task as a bundle exported for that task alone
    does, the exported task's actions come back after switching back, and a task the bundle does not know is
    refused."""
    tiny_praxis.save_checkpoint(tmp_path / "checkpoint")
    use_plugins(monkeypatch, "torch_backend", "tiny_praxis")
    for name, task, known_tasks in (("bundle", tiny_praxis.TASK, [OTHER_TASK]), ("other", OTHER_TASK, [])):
        export(
            [
                "--backend.type=torch_test",
                f"--policy.path={tmp_path / 'checkpoint'}",
                f"--output_dir={tmp_path / name}",
                f"--task={task}",
                f"--known_tasks={json.dumps(known_tasks)}",
            ]
        )
    bundle = Bundle.read(tmp_path / "bundle")
    assert not (bundle.path / TOKENIZER).exists()
    case = load_file(bundle.path / TEST_CASE)
    frames = [
        {name: values[tick] for name, values in case.items() if name not in (ACTION, NOISE)}
        for tick in range(len(case[ACTION]))
    ]
    engine = BundleEngine(bundle)

    def play(engine: BundleEngine, task: str | None = None) -> np.ndarray:
        # Every chunk of the test case, so the later chunks' program reads the task too.
        if task is not None:
            engine.set_task(task)
        engine.reset()
        return engine._play(frames, case[NOISE])[0]

    assert engine._encode(OTHER_TASK)[TASK_LENGTH].tolist() == [2]
    other = play(engine, OTHER_TASK)
    np.testing.assert_allclose(other, play(BundleEngine(Bundle.read(tmp_path / "other"))), rtol=0, atol=1e-4)
    exported = play(engine, tiny_praxis.TASK)
    np.testing.assert_allclose(exported, case[ACTION], atol=bundle.manifest.tolerance)
    assert not np.allclose(other, exported, atol=1e-3)
    with pytest.raises(ValueError, match="runs only the tasks known at export"):
        engine.set_task("close the drawer")
    assert engine.task == tiny_praxis.TASK


def test_one_known_task_leaves_the_programs_as_they_are(tmp_path, monkeypatch):
    """`--known_tasks` naming only the exported task keeps the text in the programs, with no task inputs."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, known_tasks=[tiny_praxis.TASK])
    parts = {part.name: part for part in recipe.parts()}
    assert recipe.plan().task_tokens is None
    for name in ("sample_first", "sample"):
        assert TASK_EMBEDDINGS not in parts[name].inputs and parts[name].module.text is not None
        assert not parts[name].module.masked


def test_the_test_case_holds_three_chunks_of_actions_and_noise(tmp_path, monkeypatch):
    """The noise's values are checked where the bundle plays the policy's actions with it."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    case = recipe.test_case()
    # 21 actions from the first chunk, 24 from the second, and the first of the third.
    assert case.actions.shape == (46, 7)
    assert case.noise is not None and len(case.noise) == export_praxis.CHUNKS
    assert np.isfinite(case.actions).all()


@pytest.mark.parametrize(
    "settings",
    [
        {"cfg_scale": 2.0},
        {"cfg_scale": 2.0, "cfg_video_scale": 1.0},
        {"cfg_video_scale": 1.0},
        {"num_steps": 1},
        {"num_steps": 3},
        {"num_steps": 2, "action_steps": 3},
        {"num_steps": 1, "action_steps": 2, "cfg_scale": 2.0},
    ],
    ids=[
        "actions_guided",
        "only_actions_guided",
        "no_guidance",
        "one_step",
        "three_steps",
        "more_action_steps",
        "more_guided_action_steps_than_one_step",
    ],
)
def test_parts_play_the_policy_actions_with_other_sampler_settings(tmp_path, monkeypatch, settings):
    """The parts must play the policy's actions over the test case, which `parts` checks before it yields them."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, **settings)
    parts = {part.name: part for part in recipe.parts()}
    assert list(parts) == ["encode", "start", "sample_first", "sample", "actions_first", "actions"]
    assert hasattr(parts["sample"].module, "decoder") == (settings.get("num_steps", 2) > 1)


@pytest.mark.parametrize(
    ("settings", "passes"), [({}, 3), ({"cfg_scale": 2.0}, 4)], ids=["actions_unguided", "actions_guided"]
)
def test_the_last_step_runs_only_the_passes_whose_action_velocities_it_combines(
    tmp_path, monkeypatch, settings, passes
):
    """Two steps with a guided video: the first runs the encoder tower for both texts, and the last, whose video
    moves no action, runs it for the blank caption only when the actions are guided too."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, **settings)
    sample = next(part for part in recipe.parts() if part.name == "sample")
    encoder, calls = sample.module.encoder, []
    forward = encoder.forward_chunk_causal_pair
    monkeypatch.setattr(
        encoder,
        "forward_chunk_causal_pair",
        lambda texts, *args, **kwargs: calls.extend(texts) or forward(texts, *args, **kwargs),
    )
    with torch.no_grad():
        sample.module(*sample.example_inputs)
    assert len(calls) == passes


def test_sample_returns_what_its_decoder_tower_moves(tmp_path, monkeypatch):
    """The actions reach the decoder tower only through the last step's encoder pass, which can hide a broken
    decoder from the check of `sample` on its own, so the program also returns the latents the last step reads."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    sample = next(part for part in recipe.parts() if part.name == "sample")
    with torch.no_grad():
        outputs = sample.module(*sample.example_inputs)
        decoder = sample.module.decoder
        forward = decoder.forward_chunk_causal
        monkeypatch.setattr(
            decoder,
            "forward_chunk_causal",
            lambda *args, **kwargs: torch.zeros_like(forward(*args, **kwargs)),
        )
        broken = sample.module(*sample.example_inputs)
    assert sample.outputs[0] == export_praxis.VIDEO
    assert not torch.equal(broken[0], outputs[0])


def test_the_decoder_runs_the_passes_of_a_step_as_one_batch(tmp_path, monkeypatch):
    """With a guided video, each step but the last runs the decoder tower once, on both passes, the guided one
    first, as the guidance reads them."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    sample = next(part for part in recipe.parts() if part.name == "sample")
    decoder, encoder, batches, encoded = sample.module.decoder, sample.module.encoder, [], []
    forward, pair = decoder.forward_chunk_causal, encoder.forward_chunk_causal_pair
    monkeypatch.setattr(
        encoder,
        "forward_chunk_causal_pair",
        lambda *args, **kwargs: encoded.append(pair(*args, **kwargs)) or encoded[-1],
    )
    monkeypatch.setattr(
        decoder,
        "forward_chunk_causal",
        lambda noised, cond, *args, **kwargs: batches.append(cond) or forward(noised, cond, *args, **kwargs),
    )
    with torch.no_grad():
        sample.module(*sample.example_inputs)
    assert [len(cond) for cond in batches] == [2] * (recipe.policy.sampler_settings.num_steps - 1)
    for cond, passes in zip(batches, encoded, strict=False):
        for window, (pass_cond, _) in zip(cond, passes, strict=True):
            # The decoder's window is the played chunk of its pass's conditioning.
            frames = len(window)
            assert any(
                torch.equal(window, pass_cond[0, start : start + frames])
                for start in range(0, pass_cond.shape[1], frames)
            )


def test_the_rehearsal_draws_other_noise_than_the_test_case(tmp_path, monkeypatch):
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    drawn = []
    noise = recipe._noise
    monkeypatch.setattr(recipe, "_noise", lambda seed: drawn.append(noise(seed)) or drawn[-1])
    list(recipe.parts())
    case = {chunk.tobytes() for chunk in recipe.test_case().noise}
    assert not any(chunk.tobytes() in case for chunk in drawn[0])


@pytest.mark.parametrize("enabled", [True, False])
def test_the_export_leaves_the_custom_kernels_as_it_found_them(tmp_path, monkeypatch, enabled):
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    monkeypatch.setattr(praxis_layers, "_CUSTOM_KERNELS", enabled)
    list(recipe.parts())
    assert praxis_layers.custom_kernels_enabled() == enabled


def test_encode_holds_only_the_autoencoders_encoder_half(tmp_path, monkeypatch):
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    with torch.device("meta"):
        vae = Autoencoder()
    # As the policy keeps its frozen modules: out of its submodules, so not with `policy.vae = vae`.
    recipe.policy._frozen.vae = vae
    held = {id(parameter) for parameter in export_praxis._Encode(recipe.policy, 21).parameters()}
    assert held == {id(parameter) for module in (vae.encoder, vae.conv1) for parameter in module.parameters()}


def test_encode_tiles_the_frames_as_the_policy_does(tmp_path, monkeypatch):
    """A config without the video's tiling keys tiles at the default size, as the policy's sessions do."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    policy = recipe.policy
    policy.config.model_config["video"] = {}
    encode = export_praxis._Encode(policy, 21)
    assert (encode.tile_height, encode.tile_width) == tuple(policy.variant.tile_size)
    assert (encode.aspect_tol, encode.antialias) == (policy.variant.aspect_tol, policy.variant.antialias)


def test_encode_takes_the_anchor_latent_from_the_clean_latents(tmp_path, monkeypatch):
    """The autoencoder encodes the first frame alone, so one encode of the frames also gives the anchor."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    case = recipe.test_case()
    vae, clips = recipe.policy.vae, []
    encode_eager = vae.encode_eager
    monkeypatch.setattr(
        vae, "encode_eager", lambda clip, **kwargs: clips.append(clip) or encode_eager(clip, **kwargs)
    )
    kept = recipe._executed + 1
    inputs = [torch.from_numpy(case.frame[name][:kept]) for name in [*recipe._cameras, recipe._state]]
    with torch.no_grad():
        anchor, clean, _ = export_praxis._Encode(recipe.policy, recipe._executed)(*inputs)
        expected = encode_eager(clips[0][:, :, :1])
    assert len(clips) == 1
    assert clean.shape[2] > 1
    assert torch.equal(anchor, expected)


def test_the_bundle_config_leaves_out_a_local_frozen_modules_folder(tmp_path, monkeypatch):
    # The tiny checkpoint has no text encoder to name: a folder there would load a tokenizer step.
    frozen = str(tmp_path / "frozen")
    (tmp_path / "frozen").mkdir()
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, vae_id=frozen)
    assert recipe.config.vae_id == ""
    assert recipe.policy.config.vae_id == frozen


def test_export_refuses_parts_that_play_other_actions_than_the_policy(tmp_path, monkeypatch):
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    forward = export_praxis._Actions.forward

    def drifted(self, *inputs):
        return forward(self, *inputs) + 1e-3

    monkeypatch.setattr(export_praxis._Actions, "forward", drifted)
    with pytest.raises(ValueError, match="play other actions than the policy itself"):
        list(recipe.parts())


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sample_is_checked_on_its_own_in_bfloat16(tmp_path, monkeypatch, dtype):
    """In bfloat16 the test case's chunks amplify rounding so much that it cannot tell a correct program from a
    broken one, so `sample` is checked on its own. No rerun measures the other parts' rounding."""
    parts = list(make_recipe(tmp_path / "checkpoint", monkeypatch, dtype=dtype).parts())
    checked = {part.name for part in parts if part.check is not None}
    assert checked == (set(export_praxis.MOE_PARTS) if dtype == torch.bfloat16 else set())
    for part in parts:
        if part.check is not None:
            assert part.check.failures(part.name, part.check.outputs) == []
            assert part.check.failures(part.name, [torch.zeros_like(x) for x in part.check.outputs])


@pytest.mark.parametrize(
    ("backend", "has_setting"),
    [(ExecuTorchTensorRTConfig(), True), (ExecuTorchTensorRTConfig(), False), (ExecuTorchCUDAConfig(), True)],
    ids=["tensorrt", "tensorrt_without_the_setting", "cuda"],
)
def test_the_parts_with_mixture_of_experts_layers_ask_for_tensorrts_grouped_matrix_multiply(
    tmp_path, monkeypatch, backend, has_setting
):
    """Only with a TensorRT that has the setting, since only `executorch_tensorrt` reads compile options, and the
    compile step refuses a setting that Torch-TensorRT does not have."""
    monkeypatch.setattr(export_praxis, "torch_tensorrt_has_setting", lambda name: has_setting)
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    recipe.cfg.backend = backend
    parts = list(recipe.parts())
    moe = {
        part.name
        for part in parts
        if any(isinstance(module, praxis_layers.MoEFeedForward) for module in part.module.modules())
    }
    assert moe == set(export_praxis.MOE_PARTS)
    asks = isinstance(backend, ExecuTorchTensorRTConfig) and has_setting
    assert {part.name: part.compile_options for part in parts} == {
        part.name: {"grouped_mm_kernel": True} if asks and part.name in moe else {} for part in parts
    }


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
@pytest.mark.parametrize(
    ("backend", "weights_as_inputs"),
    [
        (ExecuTorchTensorRTConfig(), False),
        (ExecuTorchTensorRTConfig(), True),
        (ExecuTorchCUDAConfig(), False),
        (ExecuTorchCUDAConfig(), True),
        (SimpleNamespace(device="cpu"), False),
    ],
    ids=["tensorrt", "tensorrt_weights_as_inputs", "cuda", "cuda_weights_as_inputs", "cpu"],
)
def test_on_cuda_the_sample_parts_take_only_the_expert_banks_as_inputs(
    tmp_path, monkeypatch, backend, weights_as_inputs
):
    """The two sample programs share the banks and build the other weights in. The CUDA backend takes every weight
    as an input with --weights_as_inputs, and off CUDA the programs follow the option."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    recipe.cfg.backend = backend
    recipe.cfg.weights_as_inputs = weights_as_inputs
    tensorrt = isinstance(backend, ExecuTorchTensorRTConfig)
    for part in recipe.parts():
        if part.name in export_praxis.MOE_PARTS:
            if not tensorrt and (weights_as_inputs or backend.device != "cuda"):
                assert part.input_weight_modules is None
                continue
            banks = {
                f"{part.name}.{path}.{name}"
                for path, layer in part.module.named_modules()
                if isinstance(layer, praxis_layers.RoutedExperts)
                for name in layer.state_dict()
            }
            assert banks and set(worker._weights_as_inputs(part, "cpu")[1]) == banks
        elif part.name == "encode":
            assert (part.input_weight_modules == ()) == tensorrt


def test_the_encode_part_encodes_the_executed_chunk_in_one_pass(tmp_path, monkeypatch):
    """Chunk by chunk, TensorRT spends about as long carrying each chunk's causal context as on the convolutions."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    encode = next(part for part in recipe.parts() if part.name == "encode")
    encode_eager, calls = recipe.policy.vae.encode_eager, []
    monkeypatch.setattr(
        recipe.policy.vae,
        "encode_eager",
        lambda *args, **kwargs: calls.append(kwargs) or encode_eager(*args, **kwargs),
    )
    with torch.no_grad():
        encode.module(*encode.example_inputs)
    assert calls == [{"streamed": False}]


def test_on_cpu_encode_is_traced_with_float32_weights_and_casts_none(tmp_path, monkeypatch):
    """On CPU the autoencoder computes in float32, so `encode` should hold float32 weights, not cast its bfloat16
    weights on every call."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    monkeypatch.setattr(praxis_vae, "Encoder", functools.partial(praxis_vae.Encoder, dim=8))
    monkeypatch.setattr(praxis_vae, "Decoder", functools.partial(praxis_vae.Decoder, dim=8))
    recipe.policy._frozen.vae = Autoencoder().to(torch.bfloat16).eval()
    # A random autoencoder encodes the policy's streamed clips and the part's one pass differently.
    recipe.tolerance = float("inf")
    parts = recipe.parts()
    encode = next(parts)
    assert encode.name == "encode"
    with torch.no_grad():
        program = torch.export.export(encode.module, encode.example_inputs, strict=False)
        program = program.run_decompositions({})
    weights = {**program.graph_signature.inputs_to_parameters, **program.graph_signature.inputs_to_buffers}
    casts = [
        node.name
        for node in program.graph.nodes
        if node.target == torch.ops.aten._to_copy.default and node.args[0].name in weights
    ]
    assert casts == []
    assert {value.dtype for value in program.state_dict.values()} == {torch.float32}
    parts.close()
    assert {parameter.dtype for parameter in recipe.policy.vae.parameters()} == {torch.bfloat16}


def test_every_chunk_reads_the_noise_and_the_kept_frames(tmp_path, monkeypatch):
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    first, later = recipe.plan().first_runs[0], recipe.plan().runs
    for runs in (first, later):
        assert runs[1].inputs == [NOISE]
        assert runs[-1].outputs == [ACTION]
        assert runs[0].inputs == [*recipe._cameras, recipe._state]


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_with_tensorrt_in_bfloat16_the_parts_trace_the_top_k_sum_as_one_plugin(tmp_path, monkeypatch, dtype):
    """Written in PyTorch, TensorRT fuses the top-k sum with the next block's norm into one slow kernel."""
    sum_rows_of_tokens = praxis_layers._sum_rows_of_tokens
    monkeypatch.setattr(export_praxis, "_top_k_sum_plugin", lambda: sum_rows_of_tokens)
    monkeypatch.setattr(export_praxis, "_take_rows_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_autoencoder_kernel_plugins", lambda: None)
    monkeypatch.setattr(export_praxis, "_expert_gate_up_plugin", lambda: None)
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, dtype=dtype)
    recipe.cfg.backend = ExecuTorchTensorRTConfig()
    seen = []
    routed = praxis_layers._routed_chunk_group

    def routed_chunk(*args):
        seen.append(praxis_layers._TOP_K_SUM)
        return routed(*args)

    monkeypatch.setattr(praxis_layers, "_routed_chunk_group", routed_chunk)
    parts = list(recipe.parts())
    bfloat16 = dtype == torch.bfloat16
    # The policy's own runs, outside the parts, keep the PyTorch sum.
    assert set(seen) <= {None, sum_rows_of_tokens}
    assert (sum_rows_of_tokens in seen) == bfloat16
    assert praxis_layers._TOP_K_SUM is None
    # The compile step registers the plugin's operator before it loads the program.
    assert {part.name: part.operator_modules for part in parts} == {
        part.name: (export_praxis.TOP_K_SUM_MODULE,)
        if bfloat16 and part.name in export_praxis.MOE_PARTS
        else ()
        for part in parts
    }


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_with_tensorrt_in_bfloat16_the_parts_trace_the_row_gather_as_one_plugin(tmp_path, monkeypatch, dtype):
    """Written in PyTorch, TensorRT runs the gather of the rows in expert order slower than the plugin."""

    def take_rows(x, index):
        return x[index]

    monkeypatch.setattr(export_praxis, "_take_rows_plugin", lambda: take_rows)
    monkeypatch.setattr(export_praxis, "_top_k_sum_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_autoencoder_kernel_plugins", lambda: None)
    monkeypatch.setattr(export_praxis, "_expert_gate_up_plugin", lambda: None)
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, dtype=dtype)
    recipe.cfg.backend = ExecuTorchTensorRTConfig()
    seen = []
    routed = praxis_layers._routed_chunk_group

    def routed_chunk(*args):
        seen.append(praxis_layers._TAKE_ROWS)
        return routed(*args)

    monkeypatch.setattr(praxis_layers, "_routed_chunk_group", routed_chunk)
    parts = list(recipe.parts())
    bfloat16 = dtype == torch.bfloat16
    # The policy's own runs, outside the parts, keep the PyTorch gather.
    assert set(seen) <= {None, take_rows}
    assert (take_rows in seen) == bfloat16
    assert praxis_layers._TAKE_ROWS is None
    # The compile step registers the plugin's operator before it loads the program.
    assert {part.name: part.operator_modules for part in parts} == {
        part.name: (export_praxis.TAKE_ROWS_MODULE,)
        if bfloat16 and part.name in export_praxis.MOE_PARTS
        else ()
        for part in parts
    }


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_with_tensorrt_in_bfloat16_the_parts_trace_the_expert_gate_up_and_swiglu_as_one_plugin(
    tmp_path, monkeypatch, dtype
):
    """As a gather, a grouped GEMM and a SwiGLU, TensorRT writes the gathered rows and both products to memory."""

    def expert_gate_up(x, index, bank, offsets):
        gate, up = torch._grouped_mm(x[index], bank, offsets).chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    def take_rows(x, index):
        return x[index]

    monkeypatch.setattr(export_praxis, "_expert_gate_up_plugin", lambda: expert_gate_up)
    monkeypatch.setattr(export_praxis, "_take_rows_plugin", lambda: take_rows)
    monkeypatch.setattr(export_praxis, "_top_k_sum_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_autoencoder_kernel_plugins", lambda: None)
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, dtype=dtype)
    recipe.cfg.backend = ExecuTorchTensorRTConfig()
    seen = []
    routed = praxis_layers._routed_chunk_group

    def routed_chunk(*args):
        seen.append(praxis_layers._EXPERT_GATE_UP)
        return routed(*args)

    monkeypatch.setattr(praxis_layers, "_routed_chunk_group", routed_chunk)
    parts = list(recipe.parts())
    bfloat16 = dtype == torch.bfloat16
    assert set(seen) <= {None, expert_gate_up}
    assert (expert_gate_up in seen) == bfloat16
    assert praxis_layers._EXPERT_GATE_UP is None
    modules = (export_praxis.TAKE_ROWS_MODULE, export_praxis.EXPERT_GATE_UP_MODULE)
    assert {part.name: part.operator_modules for part in parts} == {
        part.name: modules if bfloat16 and part.name in export_praxis.MOE_PARTS else () for part in parts
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugin runs on CUDA")
def test_the_expert_gate_up_plugin_computes_as_pytorch_does_inside_tensorrt():
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_expert_gate_up import EXPERT_GATE_UP, _expert_gate_up_eager

    if EXPERT_GATE_UP is None:
        pytest.skip("the plugin needs tcgen05 tensor cores (sm_100 or sm_110)")
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Experts of several row tiles and columns of two tiles, none of them full, an expert without rows, and each token
    # taken top_k times.
    tokens, top_k, experts, dim, hidden = 400, 2, 6, 96, 208
    x = torch.randn(tokens, dim, device="cuda", generator=generator).to(torch.bfloat16)
    bank = torch.randn(experts, dim, 2 * hidden, device="cuda", generator=generator) / dim**0.5
    bank = bank.to(torch.bfloat16)
    chosen = torch.randint(0, experts - 1, (tokens * top_k,), device="cuda", generator=generator)
    chosen[chosen == 3] = experts - 1
    _, order = chosen.sort(stable=True)
    index = torch.arange(tokens, device="cuda").repeat_interleave(top_k)[order]
    offsets = torch.bincount(chosen, minlength=experts).cumsum(0).to(torch.int32)

    class ExpertGateUp(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bank = torch.nn.Parameter(bank, requires_grad=False)

        def forward(self, x, index, offsets):
            return EXPERT_GATE_UP(x, index, self.bank, offsets)

    inputs = [x, index, offsets]
    program = torch.export.export(ExpertGateUp(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1)
    _assert_runs_in_tensorrt(compiled)
    expected = _expert_gate_up_eager(x, index, bank.unflatten(2, (2, hidden)), offsets)
    # The order of the products' float32 sums can move a bfloat16 rounding, and near zero that has no relative bound.
    torch.testing.assert_close(compiled(*inputs), expected, atol=1e-2, rtol=2**-6)


def _need_triton_op():
    """Skip without a Torch-TensorRT that makes TensorRT plugins of Triton kernels; return the module otherwise."""
    torch_tensorrt = pytest.importorskip("torch_tensorrt")
    if getattr(getattr(torch_tensorrt, "kernels", None), "triton_op", None) is None:
        pytest.skip(
            f"Torch-TensorRT {torch_tensorrt.__version__} makes no TensorRT plugin of a Triton kernel"
        )
    return torch_tensorrt


def _assert_runs_in_tensorrt(compiled):
    """The compiled module is TensorRT engines only, and at least one."""
    children = [name for name, _ in compiled.named_children()]
    assert children and all(name.startswith("_run_on_acc") for name in children), children


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugin runs on CUDA")
@pytest.mark.parametrize("top_k", [8, 6])
def test_the_top_k_sum_plugin_sums_as_pytorch_does_inside_tensorrt(top_k):
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_top_k_sum import TOP_K_SUM

    assert TOP_K_SUM is not None
    generator = torch.Generator(device="cuda").manual_seed(0)
    # A width that is no multiple of the plugin's block.
    tokens, width = 37, 2100
    rows = torch.randn(tokens * top_k, width, device="cuda", generator=generator).to(torch.bfloat16)
    rows_of_token = torch.randperm(tokens * top_k, device="cuda", generator=generator).view(tokens, top_k)
    scale = torch.rand(tokens, top_k, device="cuda", generator=generator)

    class TopKSum(torch.nn.Module):
        def forward(self, rows, rows_of_token, scale):
            return TOP_K_SUM(rows, rows_of_token, scale)

    inputs = [rows, rows_of_token, scale]
    program = torch.export.export(TopKSum(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1, disable_tf32=True)
    _assert_runs_in_tensorrt(compiled)
    expected = praxis_layers._sum_rows_of_tokens(rows, rows_of_token, scale)
    torch.testing.assert_close(compiled(*inputs), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugin runs on CUDA")
def test_the_row_gather_plugin_gathers_as_pytorch_does_inside_tensorrt():
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_take_rows import TAKE_ROWS

    assert TAKE_ROWS is not None
    generator = torch.Generator(device="cuda").manual_seed(0)
    # A width that is no multiple of the plugin's block, and each token's row taken top_k times.
    tokens, top_k, width = 37, 8, 2100
    x = torch.randn(tokens, width, device="cuda", generator=generator).to(torch.bfloat16)
    index = torch.arange(tokens, device="cuda").repeat_interleave(top_k)
    index = index[torch.randperm(index.numel(), device="cuda", generator=generator)]

    class TakeRows(torch.nn.Module):
        def forward(self, x, index):
            return TAKE_ROWS(x, index)

    inputs = [x, index]
    program = torch.export.export(TakeRows(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1)
    _assert_runs_in_tensorrt(compiled)
    assert torch.equal(compiled(*inputs), x[index])


def _refuse_loading(monkeypatch):
    """Make the recipe's policy load fail, so a test sees whether a refusal comes before it."""

    def load_policy(cfg):
        raise LoadedPolicyError

    monkeypatch.setattr(export_recipe, "load_policy", load_policy)


@pytest.mark.parametrize("quantize", ["fp8", "nvfp4"])
@pytest.mark.parametrize(
    "backend", [SimpleNamespace(device="cpu"), ExecuTorchCUDAConfig()], ids=["cpu", "cuda"]
)
def test_quantized_experts_run_only_in_tensorrt(monkeypatch, backend, quantize):
    """Other backends have no plugins for them, so the recipe refuses them before any weight loads, also on a GPU
    where PyTorch has a float8 grouped GEMM."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: (9, 0))
    _refuse_loading(monkeypatch)
    cfg = SimpleNamespace(policy=tiny_lerobot_config(), backend=backend, quantize=quantize)
    with pytest.raises(ValueError, match="needs the executorch_tensorrt backend"):
        PraxisExportRecipe.load(cfg)


@pytest.mark.parametrize("quantize", ["fp8", "nvfp4"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_quantized_experts_in_tensorrt_need_a_bfloat16_policy(monkeypatch, quantize, dtype):
    """The plugins take bfloat16 rows, and the experts' PyTorch fallback does not build in TensorRT."""
    _refuse_loading(monkeypatch)
    cfg = SimpleNamespace(
        policy=tiny_lerobot_config(dtype=dtype), backend=ExecuTorchTensorRTConfig(), quantize=quantize
    )
    with pytest.raises(ValueError, match="needs a bfloat16 policy"):
        PraxisExportRecipe.load(cfg)


def test_quantized_experts_in_tensorrt_take_the_checkpoint_dtype_when_none_is_set(monkeypatch):
    """dtype None keeps the checkpoint's own, so the recipe goes on to load it."""
    _refuse_loading(monkeypatch)
    monkeypatch.setattr(export_praxis, "_check_torch_tensorrt", lambda cfg: None)
    cfg = SimpleNamespace(
        policy=tiny_lerobot_config(dtype=None),
        backend=ExecuTorchTensorRTConfig(),
        quantize="fp8",
        max_task_tokens=None,
    )
    with pytest.raises(LoadedPolicyError):
        PraxisExportRecipe.load(cfg)


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
@pytest.mark.parametrize("quantize", ["fp8", "nvfp4"])
def test_quantized_experts_in_tensorrt_refuse_a_loaded_policy_that_is_not_bfloat16(
    tmp_path, monkeypatch, quantize
):
    """A policy that keeps its checkpoint's dtype is checked once it is loaded, before the plugins are looked up."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch, dtype=torch.float32)
    recipe.cfg.backend = ExecuTorchTensorRTConfig()
    recipe.cfg.quantize = quantize
    with pytest.raises(ValueError, match="needs a bfloat16 policy, not torch.float32"):
        next(recipe.parts())


def float8_recipe(path, monkeypatch, grouped_mm) -> PraxisExportRecipe:
    """The bfloat16 recipe of the tiny checkpoint for TensorRT with `--quantize=fp8`, with `grouped_mm` as the
    plugin of the float8 experts' grouped GEMMs and their rows rounded in PyTorch."""

    def bfloat16_plugin(*args):
        raise AssertionError("float8 experts never run the plugins of bfloat16 experts")

    # Whatever the host's GPU and Torch-TensorRT build, only the float8 plugins of the test are set, and the bfloat16
    # experts' gather plugins, which the parts of float8 experts must not name.
    monkeypatch.setattr(export_praxis, "_top_k_sum_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_expert_gate_up_plugin", lambda: bfloat16_plugin)
    monkeypatch.setattr(export_praxis, "_take_rows_plugin", lambda: bfloat16_plugin)
    monkeypatch.setattr(export_praxis, "_autoencoder_kernel_plugins", lambda: None)
    monkeypatch.setattr(export_praxis, "_float8_rows_plugin", lambda: praxis_layers._float8_rows)
    monkeypatch.setattr(export_praxis, "_float8_grouped_mm_plugin", lambda: grouped_mm)
    monkeypatch.setattr(export_praxis, "_float8_gate_up_plugin", lambda: None)
    recipe = make_recipe(path, monkeypatch, dtype=torch.bfloat16)
    recipe.cfg.backend = ExecuTorchTensorRTConfig()
    recipe.cfg.quantize = "fp8"
    return recipe


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
def test_with_tensorrt_the_float8_experts_trace_their_rounding_and_grouped_gemms_as_plugins(
    tmp_path, monkeypatch
):
    """PyTorch's float8 grouped GEMM runs only on sm_90 and sm_100, and TensorRT has no layer for it elsewhere, so
    the parts give each one to TensorRT as a plugin, with the float8 bank as it is stored."""
    banks = []

    def grouped_mm(rows, rows_scale, data, scale, offsets):
        banks.append(data)
        return praxis_layers._float8_grouped_mm_pytorch(
            rows, rows_scale, data, scale, offsets, torch.bfloat16
        )

    recipe = float8_recipe(tmp_path / "checkpoint", monkeypatch, grouped_mm)
    parts = list(recipe.parts())
    assert banks and all(data.dtype == torch.float8_e4m3fn and data.is_contiguous() for data in banks)
    assert praxis_layers._FLOAT8_GROUPED_MM is None and praxis_layers._FLOAT8_ROWS is None
    # The compile step registers the plugins' operators before it loads the program.
    modules = (export_praxis.FLOAT8_ROWS_MODULE, export_praxis.FLOAT8_GROUPED_MM_MODULE)
    assert {part.name: part.operator_modules for part in parts} == {
        part.name: modules if part.name in export_praxis.MOE_PARTS else () for part in parts
    }


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
def test_with_tensorrt_the_float8_experts_trace_their_gather_gate_up_and_swiglu_as_one_plugin(
    tmp_path, monkeypatch
):
    """As a gather, a grouped GEMM and a SwiGLU, TensorRT writes the float8 rows and both products to memory."""
    seen = []

    def gate_up(tokens, tokens_scale, index, data, scale, offsets):
        seen.append(
            (tokens.dtype, data.dtype, index.shape[0] % tokens.shape[0], index.shape[0] // tokens.shape[0])
        )
        rows, rows_scale = tokens[index], tokens_scale[index]
        out = praxis_layers._float8_grouped_mm_pytorch(rows, rows_scale, data, scale, offsets, torch.bfloat16)
        gate, up = out.chunk(2, dim=-1)
        return torch.nn.functional.silu(gate) * up

    def grouped_mm(rows, rows_scale, data, scale, offsets):
        return praxis_layers._float8_grouped_mm_pytorch(
            rows, rows_scale, data, scale, offsets, torch.bfloat16
        )

    recipe = float8_recipe(tmp_path / "checkpoint", monkeypatch, grouped_mm)
    monkeypatch.setattr(export_praxis, "_float8_gate_up_plugin", lambda: gate_up)
    parts = list(recipe.parts())
    # Each token's float8 row is rounded once and gathered once for each of its experts.
    assert seen and all(
        entry[:3] == (torch.float8_e4m3fn, torch.float8_e4m3fn, 0) and entry[3] > 1 for entry in seen
    )
    assert praxis_layers._FLOAT8_GATE_UP is None
    modules = (
        export_praxis.FLOAT8_ROWS_MODULE,
        export_praxis.FLOAT8_GROUPED_MM_MODULE,
        export_praxis.FLOAT8_GATE_UP_MODULE,
    )
    assert {part.name: part.operator_modules for part in parts} == {
        part.name: modules if part.name in export_praxis.MOE_PARTS else () for part in parts
    }


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
def test_with_tensorrt_the_float8_experts_need_the_grouped_gemm_plugin(tmp_path, monkeypatch):
    """Without it, each grouped GEMM would stay in PyTorch and split its program."""
    recipe = float8_recipe(tmp_path / "checkpoint", monkeypatch, None)
    with pytest.raises(ValueError, match="needs the float8 grouped GEMM plugin"):
        next(recipe.parts())


def nvfp4_recipe(path, monkeypatch, kernels) -> PraxisExportRecipe:
    """The bfloat16 recipe of the tiny checkpoint for TensorRT with `--quantize=nvfp4`, with `kernels` as the
    plugins of the NVFP4 experts."""
    # Whatever the host's GPU and Torch-TensorRT build, only the NVFP4 plugins of the test are set.
    monkeypatch.setattr(export_praxis, "_top_k_sum_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_expert_gate_up_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_take_rows_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_autoencoder_kernel_plugins", lambda: None)
    monkeypatch.setattr(export_praxis, "_nvfp4_plugins", lambda: kernels)
    recipe = make_recipe(path, monkeypatch, dtype=torch.bfloat16)
    recipe.cfg.backend = ExecuTorchTensorRTConfig()
    recipe.cfg.quantize = "nvfp4"
    return recipe


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
def test_with_tensorrt_the_nvfp4_experts_trace_their_steps_as_plugins(tmp_path, monkeypatch):
    """TensorRT has no layer for NVFP4 grouped GEMMs with NVFP4 rows, so the parts give the steps to TensorRT as
    plugins, with the NVFP4 bank as it is stored."""
    banks = []

    def gate_up(codes, scales, bank, offsets, row_global):
        banks.append(bank.codes)
        return praxis_layers._nvfp4_gate_up(codes, scales, bank, offsets, row_global, torch.bfloat16)

    def down(codes, scales, bank, offsets, row_global):
        banks.append(bank.codes)
        return praxis_layers._nvfp4_down(codes, scales, bank, offsets, row_global, torch.bfloat16)

    kernels = praxis_layers.Nvfp4Kernels(
        praxis_layers._nvfp4_row_globals, praxis_layers._nvfp4_rows, gate_up, down
    )
    recipe = nvfp4_recipe(tmp_path / "checkpoint", monkeypatch, kernels)
    parts = list(recipe.parts())
    assert banks and all(bank.dtype == torch.int32 and bank.is_contiguous() for bank in banks)
    assert praxis_layers._NVFP4_KERNELS is None
    assert all(
        (export_praxis.NVFP4_MODULE in part.operator_modules) == (part.name in export_praxis.MOE_PARTS)
        for part in parts
    )


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
def test_with_tensorrt_the_nvfp4_experts_need_their_plugins(tmp_path, monkeypatch):
    """Without them, each grouped GEMM would stay in PyTorch and split its program."""
    recipe = nvfp4_recipe(tmp_path / "checkpoint", monkeypatch, None)
    with pytest.raises(ValueError, match="needs the NVFP4 plugins"):
        next(recipe.parts())


@pytest.mark.parametrize(
    ("capability", "native"), [((9, 0), False), ((10, 0), True), ((11, 0), True), ((12, 1), True)]
)
def test_the_nvfp4_row_plugins_convert_with_one_instruction_from_sm_100(monkeypatch, capability, native):
    """sm_100 and later round the rows with the FP4 conversion instruction, which gives the same codes; older GPUs
    compare. Nothing else in the plugins depends on the GPU."""
    pytest.importorskip("triton")
    from lerobot.policies.praxis import export_nvfp4

    constexprs = {}

    def triton_op(name, kernel, signature, consts, **kwargs):
        constexprs[name] = consts

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
    monkeypatch.setattr(export_nvfp4, "_triton_op", lambda: triton_op)
    monkeypatch.setattr(torch.ops, "lerobot_praxis", SimpleNamespace(nvfp4_row_globals=None), raising=False)
    assert export_nvfp4._register() is not None
    assert constexprs["lerobot_praxis::take_nvfp4_rows"]["NATIVE"] is native
    assert constexprs["lerobot_praxis::nvfp4_rows"]["NATIVE"] is native
    assert "NATIVE" not in constexprs["lerobot_praxis::nvfp4_gate_up"]
    assert "NATIVE" not in constexprs["lerobot_praxis::nvfp4_down"]
    assert "NATIVE" not in constexprs["lerobot_praxis::nvfp4_row_globals"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugins run on CUDA")
def test_the_nvfp4_plugins_compute_as_pytorch_does_inside_tensorrt(monkeypatch):
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_nvfp4 import NVFP4_KERNELS

    if NVFP4_KERNELS is None:
        pytest.skip(f"Torch-TensorRT {torch_tensorrt.__version__} builds no NVFP4 plugins on this GPU")
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Experts of several row tiles, down columns ending in a partial tile, an expert without rows, segments of two
    # chunks, and each token taken top_k times.
    tokens, top_k, experts, k, h, n = 300, 2, 6, 512, 256, 400
    gate_up = praxis_layers.Nvfp4Bank(
        *praxis_layers._nvfp4_bank(torch.randn(experts, k, 2 * h, device="cuda", generator=generator) * 0.02)
    )
    down = praxis_layers.Nvfp4Bank(
        *praxis_layers._nvfp4_bank(torch.randn(experts, h, n, device="cuda", generator=generator) * 0.02)
    )
    x = (torch.randn(tokens, k, device="cuda", generator=generator) * 3).to(torch.bfloat16)
    chosen = torch.randint(0, experts - 1, (tokens, top_k), device="cuda", generator=generator)
    chosen[chosen == 3] = experts - 1
    _, order = chosen.reshape(-1).sort(stable=True)
    index = torch.arange(tokens, device="cuda").repeat_interleave(top_k)[order]
    offsets = torch.bincount(chosen.reshape(-1), minlength=experts).cumsum(0).to(torch.int32)
    segment_ends = praxis_layers._segment_ends(chosen, [180, 120], experts)

    class Experts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            for name, bank in (("gate_up", gate_up), ("down", down)):
                self.register_buffer(f"{name}_codes", bank.codes)
                self.register_buffer(f"{name}_scales", bank.scales)
                self.register_buffer(f"{name}_global", bank.global_scale)

        def bank(self, name):
            return praxis_layers.Nvfp4Bank(
                getattr(self, f"{name}_codes"),
                getattr(self, f"{name}_scales"),
                getattr(self, f"{name}_global"),
            )

        def forward(self, x, index, offsets, segment_ends):
            row_global = NVFP4_KERNELS.row_globals(x.abs().amax(dim=1, keepdim=True)[index], segment_ends)
            rows, rows_scales = NVFP4_KERNELS.rows(x, index, row_global)
            hidden, largest = NVFP4_KERNELS.gate_up(
                rows, rows_scales, self.bank("gate_up"), offsets, row_global
            )
            hidden_global = NVFP4_KERNELS.row_globals(largest, segment_ends)
            hidden_rows, hidden_scales = NVFP4_KERNELS.rows(hidden, None, hidden_global)
            out = NVFP4_KERNELS.down(hidden_rows, hidden_scales, self.bank("down"), offsets, hidden_global)
            return (
                row_global,
                rows,
                rows_scales,
                hidden,
                largest,
                hidden_global,
                hidden_rows,
                hidden_scales,
                out,
            )

    inputs = [x, index, offsets, segment_ends]
    program = torch.export.export(Experts(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1)
    _assert_runs_in_tensorrt(compiled)
    row_global, rows, rows_scales, hidden, largest, hidden_global, hidden_rows, hidden_scales, out = compiled(
        *inputs
    )
    expected_global = praxis_layers._nvfp4_row_globals(x.abs().amax(dim=1, keepdim=True)[index], segment_ends)
    expected_rows, expected_scales = praxis_layers._nvfp4_rows(x, index, expected_global)
    assert torch.equal(row_global, expected_global)
    assert torch.equal(rows, expected_rows)
    assert torch.equal(rows_scales.view(torch.uint8), expected_scales.view(torch.uint8))
    # The PyTorch sides as the export runs them, with F.silu instead of the custom SwiGLU kernel.
    monkeypatch.setattr(praxis_layers, "_CUSTOM_KERNELS", False)
    expected_hidden, _ = praxis_layers._nvfp4_gate_up(
        rows, rows_scales, gate_up, offsets, row_global, torch.bfloat16
    )
    # Only the order of the float32 sums differs: at most one bfloat16 step before the SwiGLU.
    torch.testing.assert_close(hidden, expected_hidden, rtol=2**-6, atol=1e-5)
    # Each program returns the largest magnitude of its columns, so the hidden rows' global scales are exact.
    assert torch.equal(largest.amax(dim=1), hidden.abs().amax(dim=1))
    assert torch.equal(
        hidden_global, praxis_layers._nvfp4_row_globals(hidden.abs().amax(dim=1, keepdim=True), segment_ends)
    )
    expected_hidden_rows, expected_hidden_scales = praxis_layers._nvfp4_rows(hidden, None, hidden_global)
    assert torch.equal(hidden_rows, expected_hidden_rows)
    assert torch.equal(hidden_scales.view(torch.uint8), expected_hidden_scales.view(torch.uint8))
    expected = praxis_layers._nvfp4_down(
        hidden_rows, hidden_scales, down, offsets, hidden_global, torch.bfloat16
    )
    torch.testing.assert_close(out, expected, rtol=2**-7, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugins run on CUDA")
def test_the_nvfp4_grouped_gemm_plugins_round_as_pytorch_does(monkeypatch):
    """With block scales of 1 the float32 sums of FP4 products are exact in any order at these sizes, so the plugins'
    roundings of the sums, the global scales and the SwiGLU, and their row maxima, must give the bits of the PyTorch
    sides."""
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_nvfp4 import NVFP4_KERNELS

    if NVFP4_KERNELS is None:
        pytest.skip(f"Torch-TensorRT {torch_tensorrt.__version__} builds no NVFP4 plugins on this GPU")
    monkeypatch.setattr(praxis_layers, "_CUSTOM_KERNELS", False)
    generator = torch.Generator(device="cuda").manual_seed(0)
    rows, k, h, n = 300, 512, 256, 400
    # An expert without rows, partial row tiles, and 15 rows past the last offset.
    offsets = torch.tensor([70, 0, 90, 40, 60, 25], device="cuda").cumsum(0).to(torch.int32)
    experts = offsets.shape[0]

    def exact(codes, scales):
        words = torch.randint(
            0, 256, (*codes.shape[:-1], codes.shape[-1] * 4), dtype=torch.uint8, device="cuda"
        )
        return words.view(torch.int32), torch.ones(scales.shape, device="cuda").to(scales.dtype)

    def global_scales(count, low, high):
        # Not powers of two, so that each bfloat16 rounding of a product changes some values.
        return torch.exp2(torch.empty(count, device="cuda").uniform_(low, high, generator=generator))

    def bank(k, n):
        codes, scales, _ = praxis_layers._nvfp4_bank(torch.randn(experts, k, n, device="cuda"))
        return praxis_layers.Nvfp4Bank(*exact(codes, scales), global_scales(experts, -9, -5))

    gate_up, down = bank(k, 2 * h), bank(h, n)
    row_global = global_scales(rows, -3, 3)
    codes, scales = exact(*praxis_layers._nvfp4_rows(torch.randn(rows, k, device="cuda"), None, row_global))
    hidden, largest = NVFP4_KERNELS.gate_up(codes, scales, gate_up, offsets, row_global)
    expected, expected_largest = praxis_layers._nvfp4_gate_up(
        codes, scales, gate_up, offsets, row_global, torch.bfloat16
    )
    assert torch.equal(hidden, expected)
    assert torch.equal(largest.amax(dim=1, keepdim=True), expected_largest)
    hidden_codes, hidden_scales = exact(*praxis_layers._nvfp4_rows(hidden, None, row_global))
    out = NVFP4_KERNELS.down(hidden_codes, hidden_scales, down, offsets, row_global)
    expected_out = praxis_layers._nvfp4_down(
        hidden_codes, hidden_scales, down, offsets, row_global, torch.bfloat16
    )
    assert torch.equal(out, expected_out)


def test_the_float8_grouped_gemm_plugin_is_not_registered_without_float8_tensor_cores(monkeypatch):
    """Below sm_89, such as an A100 or a Jetson Orin, Triton refuses the kernel's float8 type."""
    from lerobot.policies.praxis import export_float8_grouped_mm

    tried = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        export_float8_grouped_mm, "_triton_op", lambda: lambda *args, **kwargs: tried.append(args)
    )
    for capability in ((8, 0), (8, 6), (8, 7)):
        monkeypatch.setattr(
            torch.cuda, "get_device_capability", lambda *args, capability=capability: capability
        )
        assert export_float8_grouped_mm._register() is None
    assert tried == []


def test_the_float8_grouped_gemm_plugin_takes_the_fastest_config_torch_tensorrt_launches(monkeypatch):
    """Each GPU family has its configs fastest first. sm_90 tries the 144 KiB wgmma config only where TensorRT has
    Torch-TensorRT's CompiledKernel plugin, since TensorRT's AOT plugin launch gives a kernel 48 KiB. A config refused
    at registration gives way to the next one, down to 2 stages."""
    pytest.importorskip("triton")
    from lerobot.policies.praxis import export_float8_grouped_mm

    tried = []
    plugin, refuse_above_48_kib, refuse_three_stages = True, False, False

    def triton_op(name, kernel, signature, constexprs, *, num_warps, num_stages, **kwargs):
        tried.append(
            (constexprs["BLOCK_M"], constexprs["BLOCK_N"], constexprs["BLOCK_K"], num_warps, num_stages)
        )
        if refuse_above_48_kib and constexprs["BLOCK_K"] > 64:
            raise ValueError("triton_op needs 147456 bytes of dynamic shared memory")
        if refuse_three_stages and num_stages == 3:
            raise ValueError("triton_op needs 49168 bytes of dynamic shared memory")

    def unsupported(*args, **kwargs):
        raise RuntimeError("Triton kernel requires unsupported launch feature(s): tmem_size=128")

    def register(capability):
        tried.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
        assert export_float8_grouped_mm._register() is not None
        return list(tried)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(export_float8_grouped_mm, "_triton_op", lambda: triton_op)
    monkeypatch.setattr(export_float8_grouped_mm, "_compiled_kernel_plugin", lambda: plugin)
    assert register((9, 0)) == [(128, 256, 128, 8, 3)]
    refuse_above_48_kib = True
    assert register((9, 0)) == [(128, 256, 128, 8, 3), (128, 128, 64, 4, 3)]
    plugin, refuse_above_48_kib = False, False
    assert register((9, 0)) == [(128, 128, 64, 4, 3)]
    assert register((8, 9)) == [(128, 128, 64, 4, 3)]
    assert register((11, 0)) == [(64, 256, 64, 4, 2)]
    assert register((12, 1)) == [(128, 128, 64, 4, 3)]
    refuse_three_stages = True
    assert register((9, 0)) == [(128, 128, 64, 4, 3), (128, 128, 64, 4, 2)]
    monkeypatch.setattr(export_float8_grouped_mm, "_triton_op", lambda: unsupported)
    assert export_float8_grouped_mm._register() is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugin runs on CUDA")
def test_the_float8_grouped_gemm_plugin_multiplies_as_pytorch_does_inside_tensorrt():
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_float8_grouped_mm import FLOAT8_GROUPED_MM

    if FLOAT8_GROUPED_MM is None:
        pytest.skip(
            f"Torch-TensorRT {torch_tensorrt.__version__} builds no float8 grouped GEMM plugin on this GPU"
        )
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Sizes that are no multiples of the kernel's tiles.
    experts, k, n, count = 8, 272, 400, 1000
    data, scale = praxis_layers._float8_bank(
        torch.randn(experts, k, n, device="cuda", generator=generator) * 0.02
    )
    x = torch.randn(count, k, device="cuda", generator=generator).to(torch.bfloat16)
    rows, rows_scale = praxis_layers._float8_rows(x)
    # Uneven experts, an empty one, and every row in an expert, as the experts' dispatch sorts them.
    offsets = torch.tensor([100, 100, 350, 351, 600, 640, 900, count], dtype=torch.int32, device="cuda")

    class Experts(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("data", data)
            self.register_buffer("scale", scale)

        def forward(self, rows, rows_scale, offsets):
            return FLOAT8_GROUPED_MM(rows, rows_scale, self.data, self.scale, offsets)

    inputs = [rows, rows_scale, offsets]
    program = torch.export.export(Experts(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1)
    _assert_runs_in_tensorrt(compiled)
    expected = praxis_layers._float8_grouped_mm_pytorch(
        rows, rows_scale, data, scale, offsets, torch.bfloat16
    )
    # Only the order of the float32 sums differs.
    torch.testing.assert_close(compiled(*inputs), expected, rtol=1e-2, atol=1e-2)


def test_the_float8_gate_up_plugin_registers_on_tcgen05_and_wgmma(monkeypatch, caplog):
    """tcgen05 keeps its 40 KiB config. wgmma (sm_90) takes 144 KiB, only where TensorRT has Torch-TensorRT's
    CompiledKernel plugin, and a launch that refuses it leaves the separate grouped GEMM and SwiGLU. Other GPUs never
    register the plugin."""
    pytest.importorskip("triton")
    from lerobot.policies.praxis import export_float8_gate_up

    tried = []
    plugin, refuse_above_48_kib = True, False

    def triton_op(name, kernel, signature, constexprs, *, num_warps, num_stages, **kwargs):
        tried.append(
            (constexprs["BLOCK_M"], constexprs["BLOCK_N"], constexprs["BLOCK_K"], num_warps, num_stages)
        )
        if refuse_above_48_kib and constexprs["BLOCK_K"] > 64:
            raise ValueError("triton_op needs 147456 bytes of dynamic shared memory")

    def register(capability):
        tried.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *args: capability)
        return export_float8_gate_up._register()

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(export_float8_gate_up, "_triton_op", lambda: triton_op)
    monkeypatch.setattr(export_float8_gate_up, "_compiled_kernel_plugin", lambda: plugin)
    assert register((9, 0)) is not None and tried == [(128, 128, 128, 8, 3)]
    assert register((11, 0)) is not None and tried == [(64, 128, 64, 4, 2)]
    for capability in ((8, 0), (8, 7), (8, 9), (12, 0), (12, 1)):
        assert register(capability) is None and tried == []
    plugin = False
    assert register((9, 0)) is None and tried == []
    assert register((11, 0)) is not None and tried == [(64, 128, 64, 4, 2)]
    plugin, refuse_above_48_kib = True, True
    with caplog.at_level(logging.WARNING, logger=export_float8_gate_up.__name__):
        assert register((9, 0)) is None and tried == [(128, 128, 128, 8, 3)]
    assert "Torch-TensorRT does not build the float8 gate and up plugin" in caplog.text


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugin runs on CUDA")
def test_the_float8_gate_up_plugin_computes_as_pytorch_does_inside_tensorrt():
    torch_tensorrt = _need_triton_op()
    from lerobot.policies.praxis.export_float8_gate_up import FLOAT8_GATE_UP, _float8_gate_up_eager

    if FLOAT8_GATE_UP is None:
        pytest.skip(
            f"Torch-TensorRT {torch_tensorrt.__version__} builds no float8 gate and up plugin on this GPU"
        )
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Experts of several row tiles and columns of two tiles, none of them full, an expert without rows, and each token
    # taken top_k times.
    tokens, top_k, experts, k, hidden = 200, 2, 6, 272, 208
    data, scale = praxis_layers._float8_bank(
        torch.randn(experts, k, 2 * hidden, device="cuda", generator=generator) * 0.02
    )
    x = torch.randn(tokens, k, device="cuda", generator=generator).to(torch.bfloat16)
    rows, rows_scale = praxis_layers._float8_rows(x)
    chosen = torch.randint(0, experts - 1, (tokens * top_k,), device="cuda", generator=generator)
    chosen[chosen == 3] = experts - 1
    _, order = chosen.sort(stable=True)
    index = torch.arange(tokens, device="cuda").repeat_interleave(top_k)[order]
    offsets = torch.bincount(chosen, minlength=experts).cumsum(0).to(torch.int32)

    class GateUp(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("data", data)
            self.register_buffer("scale", scale)

        def forward(self, rows, rows_scale, index, offsets):
            return FLOAT8_GATE_UP(rows, rows_scale, index, self.data, self.scale, offsets)

    inputs = [rows, rows_scale, index, offsets]
    program = torch.export.export(GateUp(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1)
    _assert_runs_in_tensorrt(compiled)
    expected = _float8_gate_up_eager(rows, rows_scale, index, data, scale.unflatten(1, (2, hidden)), offsets)
    # The order of the products' float32 sums can move a bfloat16 rounding, and near zero that has no relative bound.
    torch.testing.assert_close(compiled(*inputs), expected, atol=1e-2, rtol=2**-6)


@pytest.mark.usefixtures("torch_tensorrt_with_every_setting")
@pytest.mark.parametrize("tensorrt", [True, False], ids=["tensorrt", "test_backend"])
def test_with_tensorrt_encode_traces_the_autoencoders_norm_steps_and_averages_as_plugins(
    tmp_path, monkeypatch, tensorrt
):
    """Written in PyTorch, TensorRT runs each norm step of the autoencoder as about five kernels."""
    kernels = praxis_vae.AutoencoderKernels(lambda x, gamma: x, lambda x, factor_t: x)
    monkeypatch.setattr(export_praxis, "_autoencoder_kernel_plugins", lambda: kernels)
    monkeypatch.setattr(export_praxis, "_top_k_sum_plugin", lambda: None)
    monkeypatch.setattr(export_praxis, "_expert_gate_up_plugin", lambda: None)
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    if tensorrt:
        recipe.cfg.backend = ExecuTorchTensorRTConfig()
    seen = []
    encode_eager = recipe.policy.vae.encode_eager

    def encode(*args, **kwargs):
        seen.append(praxis_vae._KERNELS)
        return encode_eager(*args, **kwargs)

    monkeypatch.setattr(recipe.policy.vae, "encode_eager", encode)
    parts = list(recipe.parts())
    assert seen
    assert set(seen) == ({kernels} if tensorrt else {None})
    assert praxis_vae._KERNELS is None
    # The compile step registers the plugins' operators before it loads the program.
    assert {part.name: part.operator_modules for part in parts} == {
        part.name: (export_praxis.AUTOENCODER_KERNELS_MODULE,) if tensorrt and part.name == "encode" else ()
        for part in parts
    }


@pytest.mark.parametrize("factor_t", [1, 2])
def test_the_autoencoder_plugins_pytorch_sides_compute_what_the_encoders_modules_do(factor_t):
    """So the export's checks run the values the encoder computes."""
    generator = torch.Generator().manual_seed(0)
    channels = 24
    x = torch.randn(1, channels, 2 * 3, 8, 12, generator=generator).to(torch.float16)
    norm = praxis_vae.RMSNorm(channels, images=False)
    torch.nn.init.normal_(norm.gamma, generator=generator)
    norm = norm.to(torch.bfloat16)
    expected = torch.nn.functional.silu(norm(x.float())).to(torch.float16)
    gamma = norm.gamma.reshape(-1).float()
    assert torch.equal(export_autoencoder_kernels.norm_silu_reference(x, gamma), expected)
    patches = x.reshape(1, channels, 6 // factor_t, factor_t, 4, 2, 6, 2)
    average = praxis_vae.AvgDown3D(channels, channels * factor_t, factor_t, 2)
    assert torch.equal(export_autoencoder_kernels.avg_down_reference(patches), average(x))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the plugins run on CUDA")
def test_the_autoencoder_plugins_compute_as_pytorch_does_inside_tensorrt():
    torch_tensorrt = _need_triton_op()
    kernels = export_autoencoder_kernels.AUTOENCODER_KERNELS
    assert kernels is not None
    generator = torch.Generator(device="cuda").manual_seed(0)
    # Channels and positions that are no multiple of the norm kernel's tile.
    x = torch.randn(2, 40, 3, 6, 10, device="cuda", generator=generator).to(torch.float16) * 4
    gamma = torch.rand(40, device="cuda", generator=generator) + 0.5

    class Steps(torch.nn.Module):
        def forward(self, x, gamma):
            return (
                kernels.norm_silu(x, gamma),
                kernels.avg_down(x[:, :, 1:], 1),
                kernels.avg_down(x[:, :, 1:], 2),
            )

    inputs = [x, gamma]
    program = torch.export.export(Steps(), tuple(inputs))
    compiled = torch_tensorrt.dynamo.compile(program, inputs=inputs, min_block_size=1, disable_tf32=True)
    _assert_runs_in_tensorrt(compiled)
    norm_silu, average, average_2 = compiled(*inputs)
    torch.testing.assert_close(
        norm_silu, export_autoencoder_kernels.norm_silu_reference(x, gamma), rtol=2e-3, atol=2e-3
    )
    for result, factor_t in ((average, 1), (average_2, 2)):
        expected = praxis_vae.AvgDown3D(40, 40 * factor_t, factor_t, 2)(x[:, :, 1:])
        torch.testing.assert_close(result, expected, rtol=2e-3, atol=2e-3)


def test_the_sample_decoder_decodes_a_chunk_alone_as_in_the_whole_window(tmp_path, monkeypatch):
    """`sample` decodes one chunk alone, with the rotary table of its positions in the window: it gets the whole
    window's velocity of that chunk, and the other chunk's positions give another velocity."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    parts = {part.name: part for part in recipe.parts()}
    sample = parts["sample"].module
    anchor, video, _, _, clean, _, time, *_ = parts["sample"].example_inputs
    chunks = export_praxis.WINDOW_CHUNKS
    constants = recipe.plan().constants
    ropes = [torch.from_numpy(constants[f"decoder_rope_{chunk}"]) for chunk in range(chunks)]
    dtype = sample.encoder.registers.dtype
    noised, timesteps = video.to(dtype), time.to(dtype).expand(1, chunks)
    with torch.no_grad(), recipe._plain_pytorch():
        ((cond, _),) = sample.encoder.forward_chunk_causal_pair(
            [sample.text], anchor.to(dtype), clean.to(dtype), noised, timesteps
        )
        window = sample.decoder.forward_chunk_causal(noised, cond, timesteps)
        for chunk, expected in enumerate(window.chunk(chunks, dim=2)):
            for positions, rope in enumerate(ropes):
                alone = sample.decoder.forward_chunk_causal(
                    noised.chunk(chunks, dim=2)[chunk],
                    cond.chunk(chunks, dim=1)[chunk],
                    timesteps[:, :1],
                    rope=rope,
                )
                if positions == chunk:
                    torch.testing.assert_close(alone, expected, rtol=0, atol=1e-5)
                else:
                    assert (alone - expected).abs().max() > 1e-2


def test_each_chunk_runs_the_sample_program_of_the_chunk_it_plays(tmp_path, monkeypatch):
    """The first chunk after a reset plays the first chunk of the window and every later one the second, each with
    the decoder table of its chunk; only the second reads the clean latents. Each steps only its chunk."""
    recipe = make_recipe(tmp_path / "checkpoint", monkeypatch)
    plan = recipe.plan()
    parts = {part.name: part for part in recipe.parts()}
    for runs, name, played in ((plan.first_runs[0], "sample_first", 0), (plan.runs, "sample", 1)):
        (run,) = (run for run in runs if run.program.startswith("sample"))
        assert run.program == name
        assert f"decoder_rope_{played}" in run.inputs
        assert (export_praxis.CLEAN in run.inputs) == bool(played)
        video, actions = parts[name].example_inputs[1:3]
        with torch.no_grad(), recipe._plain_pytorch():
            moved_video, moved_actions = parts[name].module(*parts[name].example_inputs)[:2]
        assert moved_video.shape == video.chunk(export_praxis.WINDOW_CHUNKS, dim=2)[played].shape
        assert moved_actions.shape == actions.chunk(export_praxis.WINDOW_CHUNKS)[played].shape


@pytest.mark.parametrize("tensorrt", [False, True], ids=["weights_as_inputs", "tensorrt"])
def test_both_sample_programs_read_one_copy_of_their_weights(tmp_path, monkeypatch, tensorrt):
    """With --weights_as_inputs, of all their weights; with TensorRT, without the option, of the expert banks."""
    tiny_praxis.save_checkpoint(tmp_path / "checkpoint")
    use_plugins(monkeypatch, "torch_backend", "tiny_praxis")
    if tensorrt:
        tiny_praxis.use_tiny_praxis(monkeypatch)
        use_test_backend_as_tensorrt(monkeypatch)
    export(
        [
            "--backend.type=torch_test",
            f"--policy.path={tmp_path / 'checkpoint'}",
            f"--output_dir={tmp_path / 'bundle'}",
            f"--task={tiny_praxis.TASK}",
            *([] if tensorrt else ["--weights_as_inputs=true"]),
        ]
    )
    manifest = Bundle.read(tmp_path / "bundle").manifest
    (first,) = (run for run in manifest.first_runs[0] if run.program == "sample_first")
    (later,) = (run for run in manifest.runs if run.program == "sample")
    weights = [name for name in first.inputs if name.startswith("sample_first.")]
    assert weights and [name for name in later.inputs if name.startswith("sample_first.")] == weights
    assert all(".routed." in name for name in weights) == tensorrt
    assert not any(name.startswith("sample.") for name in later.inputs)

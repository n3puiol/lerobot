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

"""CPU tests of the Praxis-1 adapter on a tiny random model.

The parity tests drive the LeRobot policy and the praxis repository's ``Session``
(the ``praxis`` package, when it is installed) with the same weights, the same fake
frozen parts and the same observations, and require bitwise equal commands.
"""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from lerobot.configs import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_policy_config, make_pre_post_processors
from lerobot.policies.praxis.configuration_praxis import (
    PRAXIS_ACTION_DIM,
    PRAXIS_COMMAND_DIM,
    PRAXIS_POSE_DIM,
    PraxisConfig,
)
from lerobot.policies.praxis.modeling_praxis import OBS_SCENE_SEED, PraxisPolicy
from lerobot.policies.praxis.praxis_core import layers as praxis_layers, model as praxis_model, vae
from lerobot.policies.praxis.praxis_core.action_expert import (
    ActionExpert,
    build_trunk_rope_masks,
    run_expert_on_taps_k,
    trunk_cross_attention_blocks,
)
from lerobot.policies.praxis.praxis_core.backbone import teacher_forcing_mask
from lerobot.policies.praxis.praxis_core.checkpoint import (
    EXPERT_TRUNK_ROPE,
    save_checkpoint,
    verify_checksums,
)
from lerobot.policies.praxis.praxis_core.sampler import window_time_grid
from lerobot.policies.praxis.processor_praxis import droid7_to_pose8, pose8_to_droid7, pose12_grip_to_droid7
from lerobot.utils.constants import ACTION, OBS_STATE
from lerobot.utils.rotation import Rotation

from .tiny_model import (
    LATENT_CHANNELS,
    TEXT_DIM,
    FakeAutoencoder,
    FakeTextEncoder,
    fake_observation,
    make_tiny_policy,
    tiny_lerobot_config,
    tiny_praxis_config,
)

pytest.importorskip("transformers", reason="praxis requires the praxis extra (transformers)")

REPO_ROOT = Path(__file__).resolve().parents[3]
#: LeRobot clients report the flange pose itself; the praxis session needs the frame under a descriptor.
LEROBOT_FRAME = "lerobot.flange"


def _converter():
    """The checkpoint converter of ``examples/praxis`` (a script, imported by path)."""
    import importlib.util

    path = REPO_ROOT / "examples" / "praxis" / "convert_checkpoint.py"
    spec = importlib.util.spec_from_file_location("praxis_convert_checkpoint", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _praxis_session_cls():
    """The praxis repository's ``Session`` (the reference of the parity tests), or skip."""
    pipeline = pytest.importorskip("praxis.pipeline", reason="the praxis package gives the reference Session")
    single_arm = pytest.importorskip("praxis.single_arm")
    single_arm.RIG_FRAMES.setdefault(
        LEROBOT_FRAME, single_arm.RigFrame(0.0, single_arm._rows(single_arm.NO_TURN))
    )
    return pipeline.Session


#: Options of the praxis repository's own sampler that its newer ``Session`` passes to
#: ``sample_window_joint`` (a context cache, the expert passes on a side stream, paired guidance
#: passes). Each gives the same bits there; the vendored sampler does not have them. The parity tests
#: compare the glue around one model (the LeRobot one), so the reference model drops them.
REFERENCE_ONLY_SAMPLER_OPTIONS = ("ctx_cache", "overlap_expert", "pair_cfg")


class _ReferenceModel:
    """The LeRobot model as the reference ``Session`` calls it."""

    def __init__(self, model: torch.nn.Module) -> None:
        self._model = model

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._model, name)

    def sample_window_joint(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        for name in REFERENCE_ONLY_SAMPLER_OPTIONS:
            kwargs.pop(name, None)
        return self._model.sample_window_joint(*args, **kwargs)


class _ReferencePipeline:
    """What the praxis repository's ``PraxisPipeline`` exposes to a ``Session``, with the same parts."""

    def __init__(self, policy: PraxisPolicy) -> None:
        self.policy = _ReferenceModel(policy.model)
        self.vae = FakeAutoencoder()
        self.text = FakeTextEncoder()
        self.device = torch.device("cpu")
        self.stats = policy.stats
        self.variant = policy.variant
        self.sampler = policy.sampler_settings
        self.embodiment = "single_arm"
        self._cache: dict[str, torch.Tensor] = {}

    def encode_text(self, prompt: str) -> torch.Tensor:
        if prompt not in self._cache:
            self._cache[prompt] = self.text.encode([prompt])[0]
        return self._cache[prompt]

    def encode_uncond_text(self) -> torch.Tensor:
        return self.encode_text(self.variant.blank_caption)


def _reference_obs(observations: list[dict]) -> dict:
    """The praxis observation stack of a list of LeRobot observations (the last 25)."""
    rows = observations[-25:]
    ext = np.stack(
        [
            (o["observation.images.exterior"][0] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            for o in rows
        ]
    )
    wrist = np.stack(
        [
            (o["observation.images.wrist"][0] * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
            for o in rows
        ]
    )
    pose8 = np.stack([droid7_to_pose8(o[OBS_STATE][0].numpy()) for o in rows])
    return {
        "image.exterior": ext,
        "image.wrist": wrist,
        "robot_state.ee_pose": pose8[:, :7],
        "grip": pose8[:, 7:8],
        "descriptor": LEROBOT_FRAME,
        "task": rows[-1]["task"][0],
    }


# ---------------------------------------------------------------------------
# Registration and config
# ---------------------------------------------------------------------------


def test_factory_registers_praxis() -> None:
    assert get_policy_class("praxis") is PraxisPolicy
    config = make_policy_config("praxis")
    assert isinstance(config, PraxisConfig)
    assert config.chunk_size == 24 and config.num_steps == 2 and config.max_context_chunks == 1
    # the recommended settings of `praxis-1-droid`
    assert (config.t_shift, config.cfg_scale, config.cfg_video_scale) == (12.5, 1.0, 4.0)


def test_config_round_trip_keeps_the_praxis_config(tmp_path: Path) -> None:
    config = tiny_lerobot_config(num_steps=3)
    config._save_pretrained(tmp_path)
    loaded = PreTrainedConfig.from_pretrained(tmp_path, cli_overrides=["--cfg_scale=1.0"])
    assert isinstance(loaded, PraxisConfig)
    assert loaded.model_config == tiny_praxis_config()
    assert loaded.num_steps == 3 and loaded.cfg_scale == 1.0


def test_config_rejects_bad_values() -> None:
    with pytest.raises(ValueError, match="attention_backend"):
        tiny_lerobot_config(attention_backend="sdpa")
    with pytest.raises(ValueError, match="n_action_steps"):
        tiny_lerobot_config(n_action_steps=25)
    with pytest.raises(ValueError, match="max_context_chunks"):
        tiny_lerobot_config(max_context_chunks=4)
    with pytest.raises(ValueError, match="action_steps"):
        tiny_lerobot_config(num_steps=3, action_steps=2)
    config = tiny_lerobot_config()
    config.input_features.pop("observation.images.wrist")
    with pytest.raises(ValueError, match="camera inputs"):
        config.validate_features()


def test_processors_are_identity(tmp_path: Path) -> None:
    from lerobot.policies.praxis.praxis_core.single_arm import _tile_view
    from lerobot.processor import PolicyProcessorPipeline

    config = tiny_lerobot_config()
    pre, post = make_pre_post_processors(config, None)
    obs = fake_observation(0)
    out = pre(obs)
    # cameras: each view is its tile (32 x 64 for the tiny checkpoint), the bytes of the praxis canvas
    tile = _tile_view(_to_hwc_uint8(obs["observation.images.exterior"][0]), 32, 64, 0.03)[0].float() / 255
    assert torch.equal(out["observation.images.exterior"][0], tile)
    assert out["observation.images.wrist"].shape == (1, 3, 32, 64)
    assert torch.equal(
        pre(out)["observation.images.exterior"], out["observation.images.exterior"]
    )  # idempotent
    # state: the DROID pose becomes the praxis pose8
    state7 = obs[OBS_STATE].numpy()
    assert torch.equal(out[OBS_STATE], torch.from_numpy(droid7_to_pose8(state7)))
    assert out[OBS_STATE].shape == (1, PRAXIS_POSE_DIM)
    # command: the wire pose and the gripper become the DROID 7 values
    rot = Rotation.euler_xyz_to_matrix(np.array([[3.0, 0.1, 0.2]]))[0]
    command = torch.from_numpy(np.concatenate([[0.5, 0.0, 0.4], rot.reshape(-1), [0.25]]).astype(np.float32))[
        None
    ]
    want = pose12_grip_to_droid7(command[0, :12].numpy(), 0.25)
    np.testing.assert_array_equal(post(command)[0].numpy(), want)
    pre.save_pretrained(tmp_path)
    post.save_pretrained(tmp_path)
    assert (tmp_path / "policy_preprocessor.json").is_file()
    assert (tmp_path / "policy_postprocessor.json").is_file()
    loaded = PolicyProcessorPipeline.from_pretrained(tmp_path, config_filename="policy_preprocessor.json")
    assert [type(step).__name__ for step in loaded.steps] == [type(step).__name__ for step in pre.steps]
    assert torch.equal(loaded(obs)[OBS_STATE], out[OBS_STATE])


def test_tile_step_follows_the_checkpoint_antialias() -> None:
    """With `video.antialias` the tile step applies the fit rule of `praxis-1-droid`, bit for bit."""
    from lerobot.policies.praxis.praxis_core.single_arm import _tile_view

    model_config = tiny_praxis_config()
    model_config["video"]["antialias"] = True
    config = tiny_lerobot_config(image_shape=(3, 72, 128), model_config=model_config)
    pre, _ = make_pre_post_processors(config, None)
    obs = fake_observation(0, image_shape=(3, 72, 128))
    out = pre(obs)
    frame = _to_hwc_uint8(obs["observation.images.wrist"][0])
    smooth = _tile_view(frame, 32, 64, 0.03, antialias=True)[0].float() / 255
    assert torch.equal(out["observation.images.wrist"][0], smooth)
    assert not torch.equal(smooth, _tile_view(frame, 32, 64, 0.03)[0].float() / 255)


def _to_hwc_uint8(image: torch.Tensor) -> np.ndarray:
    return (image * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()


# ---------------------------------------------------------------------------
# Pose math
# ---------------------------------------------------------------------------


def test_euler_round_trip() -> None:
    rng = np.random.default_rng(0)
    rpy = np.stack(
        [
            rng.uniform(-np.pi, np.pi, 200),
            rng.uniform(-np.pi / 2 + 0.05, np.pi / 2 - 0.05, 200),
            rng.uniform(-np.pi, np.pi, 200),
        ],
        axis=1,
    )
    back = Rotation.matrix_to_euler_xyz(Rotation.euler_xyz_to_matrix(rpy))
    np.testing.assert_allclose(back, rpy, atol=1e-9)


def test_pose_round_trips() -> None:
    rows = np.array(
        [[0.5, -0.1, 0.3, 3.0, 0.2, -0.4, 0.7], [0.4, 0.2, 0.5, -2.9, -0.3, 1.2, 1.3]], dtype=np.float32
    )
    pose8 = droid7_to_pose8(rows)
    assert pose8.shape == (2, 8) and pose8.dtype == np.float32
    assert np.allclose(np.linalg.norm(pose8[:, 3:7], axis=1), 1.0, atol=1e-6)
    assert pose8[1, 7] == 1.0  # the gripper is clipped to [0, 1]
    back = pose8_to_droid7(pose8)
    np.testing.assert_allclose(back[:, :6], rows[:, :6], atol=1e-5)
    rot = Rotation.euler_xyz_to_matrix(rows[:1, 3:6])[0]
    pose12 = np.concatenate([rows[0, :3], rot.reshape(-1)]).astype(np.float32)
    row = pose12_grip_to_droid7(pose12, 0.25)
    np.testing.assert_allclose(row[:6], rows[0, :6], atol=1e-5)
    assert row[6] == np.float32(0.25)


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("antialias", [False, True])
def test_select_action_matches_the_praxis_session_bitwise(antialias: bool) -> None:
    """The LeRobot glue (images, poses, history, seeds) gives the praxis commands, bit for bit.

    With `video.antialias` (`praxis-1-droid`) the preprocessor makes the tiles with the fit rule and the policy
    feeds them to the session as they are; the praxis session gets the raw frames.
    """
    model_config = tiny_praxis_config()
    model_config["video"]["antialias"] = antialias
    image_shape = (3, 72, 128) if antialias else (3, 36, 64)
    policy = make_tiny_policy(
        seed=1, n_action_steps=24, max_context_chunks=1, model_config=model_config, image_shape=image_shape
    )
    reference = _praxis_session_cls()(
        _ReferencePipeline(policy),
        prompt="",
        seed=policy.config.seed,
        max_context_chunks=1,
        control_mode="none",
        exec_horizon=24,
    )  # type: ignore[arg-type]
    pre, post = make_pre_post_processors(policy.config, None)
    observations: list[dict] = []
    policy.reset()
    actions: list[torch.Tensor] = []
    for step in range(22):  # 21 rows of the first chunk, then the first row of the second
        obs = fake_observation(step, image_shape=image_shape)
        observations.append(obs)
        command = policy.select_action(pre(obs))
        assert command.shape == (1, PRAXIS_COMMAND_DIM)
        actions.append(post(command)[0])
    # Chunk 0 (cold start, 21 rows) and chunk 1 (depth 1, 24 rows) through the praxis session.
    res0 = reference.step(_reference_obs(observations[:1]))
    res1 = reference.step(_reference_obs(observations[:22]))
    assert len(res0.commands) == 21 and len(res1.commands) == 24
    assert res1.depth == 1
    expected = [pose12_grip_to_droid7(c["robot_command"]["pose"], c["target_grip"]) for c in res0.commands]
    expected.append(
        pose12_grip_to_droid7(res1.commands[0]["robot_command"]["pose"], res1.commands[0]["target_grip"])
    )
    for step, (got, want) in enumerate(zip(actions, expected, strict=True)):
        assert got.shape == (PRAXIS_ACTION_DIM,)
        np.testing.assert_array_equal(got.numpy(), want, err_msg=f"step {step}")
    session = policy.sessions()[0]
    assert session is not None and session.state.stream.depth == 1
    assert policy.count_queued_actions() == 23


def test_scene_seed_selects_the_sampler_seed() -> None:
    policy = make_tiny_policy(seed=2)
    policy.reset()
    obs = fake_observation(0)
    obs[OBS_SCENE_SEED] = torch.tensor([[3.0]])
    first_seeded = policy.select_action(obs)[0].clone()
    session = policy.sessions()[0]
    assert session is not None and session.seed == policy.config.seed + policy.config.seed_stride * 3
    policy.reset()
    obs.pop(OBS_SCENE_SEED)
    first_unseeded = policy.select_action(obs)[0]
    assert policy.sessions()[0].seed == policy.config.seed  # type: ignore[union-attr]
    assert not torch.equal(first_seeded, first_unseeded)


def test_batched_environments_match_single_runs() -> None:
    policy = make_tiny_policy(seed=3)
    single = []
    for env in range(2):
        policy.reset()
        obs = fake_observation(0, seed=env)
        obs[OBS_SCENE_SEED] = torch.tensor([[float(env)]])
        single.append(policy.select_action(obs)[0])
    policy.reset()
    a, b = fake_observation(0, seed=0), fake_observation(0, seed=1)
    batch = {k: torch.cat([a[k], b[k]]) if isinstance(a[k], torch.Tensor) else a[k] + b[k] for k in a}
    batch[OBS_SCENE_SEED] = torch.tensor([[0.0], [1.0]])
    out = policy.select_action(batch)
    assert out.shape == (2, PRAXIS_COMMAND_DIM)
    assert torch.equal(out[0], single[0]) and torch.equal(out[1], single[1])


def test_short_execution_horizon_is_stateless() -> None:
    policy = make_tiny_policy(seed=4, n_action_steps=8)
    policy.reset()
    for step in range(9):
        policy.select_action(fake_observation(step))
    session = policy.sessions()[0]
    assert session is not None and session.state.stateless
    assert session.state.stream.depth == 0


def test_predict_action_chunk_pads_the_first_chunk() -> None:
    policy = make_tiny_policy(seed=5)
    policy.reset()
    chunk = policy.predict_action_chunk(fake_observation(0))
    assert chunk.shape == (1, 24, PRAXIS_COMMAND_DIM)
    assert torch.equal(chunk[0, 20], chunk[0, 23])  # 21 real rows, padded with the last one


def test_reset_and_drop_queued_actions() -> None:
    policy = make_tiny_policy(seed=6)
    policy.reset()
    policy.select_action(fake_observation(0))
    assert policy.count_queued_actions() == 20
    session = policy.sessions()[0]
    assert session is not None and session.state.restart_count == 0
    policy.drop_queued_actions()
    assert policy.count_queued_actions() == 0
    assert session.state.restart_count == 1  # the chunk was cut short: the next call is a cold start
    policy.select_action(fake_observation(1))
    assert policy.count_queued_actions() == 20 and session.state.stream.depth == 0
    policy.drop_queued_actions()
    policy.drop_queued_actions()  # nothing queued: nothing to restart
    assert session.state.restart_count == 2
    policy.reset()
    assert policy.sessions() == []


def test_return_prediction_gives_frames_for_both_cameras() -> None:
    policy = make_tiny_policy(seed=7, return_prediction=True)
    policy.reset()
    out = policy.select_action(fake_observation(0))
    assert isinstance(out, dict) and ACTION in out and "prediction" in out
    frames = out["prediction"]["observation"]
    assert set(frames) == {"observation.images.exterior", "observation.images.wrist"}
    assert frames["observation.images.exterior"].shape[1:] == (3, 32, 64)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def test_convert_and_load_pretrained(tmp_path: Path) -> None:
    convert = _converter().convert

    policy = make_tiny_policy(seed=8)
    src = tmp_path / "praxis"
    save_checkpoint(src, policy.model.state_dict(), policy.config.model_config)
    assert (src / "config.json").is_file()
    out = convert(
        src,
        tmp_path / "lerobot",
        link=False,
        device="cpu",
        attention_backend="eager",
        image_shape=(3, 36, 64),
    )
    assert (out / "config.json").is_file() and (out / "policy_preprocessor.json").is_file()
    assert json.loads((out / "config.json").read_text())["type"] == "praxis"
    verify_checksums(out)  # the directory's own list: the shards, the index and the LeRobot config
    loaded = _load_without_frozen_parts(out)
    for (name, p), (_, q) in zip(
        policy.model.state_dict().items(), loaded.model.state_dict().items(), strict=True
    ):
        assert torch.equal(p, q), name
    loaded.vae, loaded.text_encoder = FakeAutoencoder(), FakeTextEncoder()
    policy.reset(), loaded.reset()
    obs = fake_observation(0)
    assert torch.equal(policy.select_action(obs), loaded.select_action(obs))


def _load_without_frozen_parts(path: Path) -> PraxisPolicy:
    """``PraxisPolicy.from_pretrained`` without the download of the Wan2.2 VAE and Qwen3.5."""
    config = PreTrainedConfig.from_pretrained(path)
    with torch.device("meta"):
        policy = PraxisPolicy(config)
    PraxisPolicy._load_weights(policy, PraxisPolicy._resolve_weight_files(str(path)), torch.device("cpu"))
    return policy.eval()


def test_save_pretrained_writes_shards_that_load_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``save_pretrained`` writes the transformers layout (policy-prefixed names); it loads bitwise."""
    policy = make_tiny_policy(seed=11)
    monkeypatch.setattr(PraxisPolicy, "_max_shard_size", 200_000)  # bytes: several shards for the tiny model
    out = tmp_path / "saved"
    policy.save_pretrained(out)
    shards = sorted(out.glob("model-*-of-*.safetensors"))
    assert (out / "model.safetensors.index.json").is_file() and len(shards) >= 2
    assert not (out / "model.safetensors").exists()
    loaded = _load_without_frozen_parts(out)
    for (name, p), (_, q) in zip(policy.state_dict().items(), loaded.state_dict().items(), strict=True):
        assert torch.equal(p, q), name
    loaded.vae, loaded.text_encoder = FakeAutoencoder(), FakeTextEncoder()
    policy.reset(), loaded.reset()
    obs = fake_observation(3)
    assert torch.equal(policy.select_action(obs), loaded.select_action(obs))


def test_from_pretrained_leaves_the_weights_trainable_and_honours_strict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Loading does not freeze the weights; a tensor the model lacks is refused only under ``strict``."""
    from safetensors.torch import load_file, save_file

    monkeypatch.setattr(PraxisPolicy, "_load_frozen_parts", lambda self: None)
    policy = make_tiny_policy(seed=12)
    out = tmp_path / "saved"
    policy.save_pretrained(out)
    config = PreTrainedConfig.from_pretrained(out)
    loaded = PraxisPolicy.from_pretrained(out, config=config)
    assert all(p.requires_grad for p in loaded.model.parameters())
    weights = load_file(str(out / "model.safetensors"))
    weights["model.extra.weight"] = torch.zeros(2)
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    PraxisPolicy.from_pretrained(out, config=config, strict=False)
    with pytest.raises(RuntimeError, match="1 unexpected"):
        PraxisPolicy.from_pretrained(out, config=config, strict=True)
    del weights["model.extra.weight"], weights[next(k for k in weights if k.endswith(".weight"))]
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(RuntimeError, match="1 missing"):
        PraxisPolicy.from_pretrained(out, config=config, strict=False)


# ---------------------------------------------------------------------------
# Text encoder weight repair (transformers >= 5.4 reports Qwen3.5 text tensors as missing)
# ---------------------------------------------------------------------------


def test_repair_language_model_weights(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from lerobot.policies.praxis.praxis_core.text_encoder import _repair_language_model_weights

    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = torch.nn.Linear(4, 3)
            self.visual = torch.nn.Linear(2, 2)

    model = Tiny()
    stored_w, stored_b = torch.arange(12.0).view(3, 4), torch.tensor([1.0, 2.0, 3.0])
    save_file(
        {
            "model.language_model.weight": stored_w,
            "model.language_model.bias": stored_b,
            "model.visual.weight": torch.ones(2, 2),
        },
        str(tmp_path / "model-00001-of-00001.safetensors"),
    )
    _repair_language_model_weights(
        model, tmp_path, {"missing_keys": ["language_model.weight", "language_model.bias"]}
    )
    assert torch.equal(model.language_model.weight.data, stored_w)
    assert torch.equal(model.language_model.bias.data, stored_b)
    _repair_language_model_weights(model, tmp_path, {"missing_keys": []})  # nothing to do
    with pytest.raises(RuntimeError, match="missing from the checkpoint"):
        _repair_language_model_weights(model, tmp_path, {"missing_keys": ["language_model.nope"]})


@pytest.mark.parametrize("host", ["tf32_flags", "precision_high", "backend_tf32"])
def test_numerics_guard_pins_and_restores_the_host_settings(host: str) -> None:
    """The guard pins the praxis numerics and gives the host its settings back, however they were
    set: the legacy TF32 flags (lerobot-eval `--tf32`), `set_float32_matmul_precision`, or the
    per-backend `fp32_precision` of PyTorch 2.9+ (which the global switch cannot report)."""
    from lerobot.policies.praxis.modeling_praxis import _praxis_numerics

    cudnn, matmul = torch.backends.cudnn, torch.backends.cuda.matmul
    saved = (cudnn.benchmark, cudnn.allow_tf32, torch.get_float32_matmul_precision())
    try:
        cudnn.benchmark, cudnn.allow_tf32 = True, False
        if host == "tf32_flags":
            matmul.allow_tf32 = True
        elif host == "precision_high":
            torch.set_float32_matmul_precision("high")
        else:
            matmul.fp32_precision = "tf32"  # legacy `get_float32_matmul_precision` now raises
            with pytest.raises(RuntimeError):
                torch.get_float32_matmul_precision()
        with _praxis_numerics():
            assert (cudnn.benchmark, cudnn.allow_tf32, matmul.allow_tf32) == (False, True, False)
            assert torch.get_float32_matmul_precision() == "highest"
            assert matmul.fp32_precision == "ieee"
        assert (cudnn.benchmark, cudnn.allow_tf32) == (True, False)
        assert matmul.fp32_precision == "tf32"
        if host != "backend_tf32":
            assert torch.get_float32_matmul_precision() == "high"
        # Whatever the host did, the guard leaves torch able to report the global precision again
        # after the host's own reset, and a second guard still runs.
        torch.set_float32_matmul_precision("highest")
        with _praxis_numerics():
            pass
        assert torch.get_float32_matmul_precision() == "highest"
    finally:
        cudnn.benchmark, cudnn.allow_tf32 = saved[:2]
        torch.set_float32_matmul_precision(saved[2])


def test_from_pretrained_applies_the_requested_dtype_to_the_weights_only(tmp_path: Path) -> None:
    """``config.dtype`` casts the parameters; the float32 buffers (routing biases) keep their dtype."""
    convert = _converter().convert

    policy = make_tiny_policy(seed=12)
    src = tmp_path / "praxis"
    save_checkpoint(src, policy.model.state_dict(), policy.config.model_config)
    out = convert(
        src,
        tmp_path / "lerobot",
        link=False,
        device="cpu",
        attention_backend="eager",
        image_shape=(3, 36, 64),
    )
    for dtype in (torch.float32, torch.bfloat16):
        config = PreTrainedConfig.from_pretrained(out)
        config.dtype = dtype
        with torch.device("meta"):
            loaded = PraxisPolicy(config)
        PraxisPolicy._load_weights(loaded, PraxisPolicy._resolve_weight_files(str(out)), torch.device("cpu"))
        assert {p.dtype for p in loaded.model.parameters()} == {dtype}
        biases = [b for n, b in loaded.model.named_buffers() if n.endswith("expert_bias")]
        assert biases and all(b.dtype == torch.float32 for b in biases)
        for (name, p), (_, q) in zip(
            policy.model.state_dict().items(), loaded.model.state_dict().items(), strict=True
        ):
            assert torch.equal(p.to(q.dtype), q), name


def test_frozen_parts_use_the_loading_options(monkeypatch: pytest.MonkeyPatch) -> None:
    import lerobot.policies.praxis.modeling_praxis as modeling

    calls: list[tuple] = []
    monkeypatch.setattr(
        modeling,
        "hf_hub_download",
        lambda repo, filename, **kw: calls.append(("file", repo, filename, kw)) or "/tmp/x",
    )
    monkeypatch.setattr(
        modeling, "snapshot_download", lambda repo, **kw: calls.append(("dir", repo, kw)) or "/tmp/y"
    )
    options = {"cache_dir": "/cache", "local_files_only": True, "token": "t"}
    assert modeling._resolve_weight_file("org/vae:weights.pth", "default.pth", **options) == "/tmp/x"
    assert modeling._resolve_model_dir("org/text", **options) == "/tmp/y"
    assert calls == [("file", "org/vae", "weights.pth", options), ("dir", "org/text", options)]


def test_kernels_import_without_triton() -> None:
    """The kernel modules import on hosts without Triton (macOS, CPU CI); the fast paths stay off."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['triton'] = None; sys.modules['triton.language'] = None; "
        "from lerobot.policies.praxis.praxis_core.kernels import layers_triton as l, vae_encoder_triton as v; "
        "assert not l.HAS_TRITON and not v.HAS_TRITON; "
        "from lerobot.policies.praxis.praxis_core.text_encoder import pin_fla_kernels; "
        "assert pin_fla_kernels() == {}; print('ok')"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-2000:]


def test_vae_convolutions_run_in_float32_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most CPUs have no fast float16 or bfloat16 3-D convolution, so the eager VAE runs them in float32."""
    monkeypatch.setattr(vae, "Encoder", partial(vae.Encoder, dim=8))
    monkeypatch.setattr(vae, "Decoder", partial(vae.Decoder, dim=8))
    model = vae.Autoencoder().to(torch.bfloat16).eval()
    dtypes = set()
    for module in model.modules():
        if isinstance(module, vae.CausalConv3d):
            module.register_forward_hook(lambda _module, _args, out: dtypes.add(out.dtype))

    latent = model.encode_eager(torch.zeros(1, 3, 1, 32, 32, dtype=torch.uint8))
    model.decode(latent)

    assert dtypes == {torch.float32}
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_one_instruction_row_serves_every_environment() -> None:
    """A single task string tokenizes to one row; every environment of the batch takes it."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    policy = make_tiny_policy(seed=5)
    policy.reset()
    obs = fake_observation(0)
    batch = {k: (torch.cat([v, v]) if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
    batch["task"] = "Pick up the red cube."  # one string for two environments
    batch[OBS_LANGUAGE_TOKENS] = torch.tensor([[11, 12, 13, 0]])
    batch[OBS_LANGUAGE_ATTENTION_MASK] = torch.tensor([[True, True, True, False]])
    out = policy.select_action(batch)
    assert out.shape == (2, PRAXIS_COMMAND_DIM)
    assert all(env.text is not None for env in policy.sessions())
    assert torch.equal(policy.sessions()[0].text, policy.sessions()[1].text)


def test_predict_action_chunk_takes_the_executed_frames_as_a_stack() -> None:
    """A caller that executes whole chunks hands over the executed frames as a stack; the next
    chunk then equals the one of a call-per-frame rollout (same history, same context)."""
    policy = make_tiny_policy(seed=7)
    policy.reset()
    rows = [policy.select_action(fake_observation(s))[0] for s in range(45)]  # chunk 0: 21 rows, chunk 1: 24
    chunked = make_tiny_policy(seed=7)
    chunked.reset()
    first = chunked.predict_action_chunk(fake_observation(0))[0]
    assert torch.equal(first[:21], torch.stack(rows[:21]))
    since = [fake_observation(s) for s in range(1, 22)]  # the observations since the first call
    stack = {
        key: torch.stack([obs[key][0] for obs in since])[None] if isinstance(value, torch.Tensor) else value
        for key, value in since[0].items()
    }
    second = chunked.predict_action_chunk(stack)[0]
    assert torch.equal(second, torch.stack(rows[21:45]))
    assert chunked.sessions()[0].state.stream.depth == 1  # the context carried over
    # the state of every frame is needed with a frame stack
    bad = dict(stack, **{OBS_STATE: stack[OBS_STATE][:, :3]})
    with pytest.raises(ValueError, match="state of every frame"):
        chunked.predict_action_chunk(bad)


def test_predict_action_chunk_drops_the_frames_of_the_padded_rows() -> None:
    """The first chunk of a window has 21 real commands, padded to 24 with the last one. A caller
    that executes all 24 rows and hands over the 24 frames gets the chunk of a caller that executed
    the 21 real ones: the frames of the padded rows would shift the context by 3 frames."""

    def stack_of(steps: range) -> dict:
        since = [fake_observation(s) for s in steps]
        return {
            key: torch.stack([obs[key][0] for obs in since])[None]
            if isinstance(value, torch.Tensor)
            else value
            for key, value in since[0].items()
        }

    chunks = []
    for executed in (21, 24):
        policy = make_tiny_policy(seed=7)
        policy.reset()
        policy.predict_action_chunk(fake_observation(0))
        chunks.append(policy.predict_action_chunk(stack_of(range(1, executed + 1)))[0])
        assert policy.sessions()[0].state.stream.depth == 1
        # the second chunk has 24 real rows: 24 frames after it are all context
        chunks.append(policy.predict_action_chunk(stack_of(range(executed + 1, executed + 25)))[0])
    assert torch.equal(chunks[0], chunks[2])
    assert not torch.equal(chunks[1], chunks[3])  # the frames differ (steps 22-45 against 25-48)


def test_tokenizer_step_strips_the_instruction() -> None:
    """The step tokenizes the instruction as the praxis session and data module hand it to the text
    encoder: stripped of surrounding whitespace, a blank one as a single space."""
    from lerobot.lerobot_types import TransitionKey
    from lerobot.policies.praxis.processor_praxis import PraxisTokenizerProcessorStep
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    seen: list[str] = []

    class FakeTokenizer:
        def __call__(self, text: list[str], **kwargs) -> dict[str, torch.Tensor]:
            seen.extend(text)
            width = max(len(t) for t in text)
            return {
                "input_ids": torch.ones(len(text), width, dtype=torch.int64),
                "attention_mask": torch.ones(len(text), width, dtype=torch.int64),
            }

    step = PraxisTokenizerProcessorStep(tokenizer_id="unused")
    step.tokenizer = FakeTokenizer()
    out = step(
        {
            TransitionKey.OBSERVATION: {},
            TransitionKey.COMPLEMENTARY_DATA: {"task": [" Pick up the cube.\n", "  "]},
        }
    )
    assert seen == ["Pick up the cube.", " "]
    assert out[TransitionKey.OBSERVATION][OBS_LANGUAGE_TOKENS].dtype == torch.int64
    assert out[TransitionKey.OBSERVATION][OBS_LANGUAGE_ATTENTION_MASK].dtype == torch.bool
    out = step({TransitionKey.OBSERVATION: {}, TransitionKey.COMPLEMENTARY_DATA: {"task": "Open it.  "}})
    assert seen[-1] == "Open it." and out[TransitionKey.OBSERVATION][OBS_LANGUAGE_TOKENS].shape[0] == 1


def test_token_rows_must_be_one_or_one_per_environment() -> None:
    from lerobot.utils.constants import OBS_LANGUAGE_TOKENS

    policy = make_tiny_policy(seed=9)
    policy.reset()
    obs = fake_observation(0)
    batch = {k: (torch.cat([v, v, v]) if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
    batch["task"] = ["a", "b", "c"]
    batch[OBS_LANGUAGE_TOKENS] = torch.tensor([[11, 12], [13, 14]])  # two rows for three environments
    with pytest.raises(ValueError, match="one row per environment"):
        policy.select_action(batch)
    batch[OBS_LANGUAGE_TOKENS] = torch.tensor([[11, 12]]).expand(3, 2, 2)  # a stacked (B, T, L) tensor
    with pytest.raises(ValueError, match="must be \\(rows, length\\)"):
        policy.select_action(batch)


def test_config_rejects_bad_seeds_and_time_grid() -> None:
    with pytest.raises(ValueError, match="seed"):
        tiny_lerobot_config(seed=-1)
    with pytest.raises(ValueError, match="seed_stride"):
        tiny_lerobot_config(seed_stride=0)
    with pytest.raises(ValueError, match="t_shift"):
        tiny_lerobot_config(t_shift=0.0)


@pytest.mark.parametrize(
    ("backend", "capability", "block", "want"),
    [
        ("flash", (10, 3), 128, 256),  # GB300
        ("flash", (10, 0), 128, 256),  # B200
        ("flash", (10, 0), 512, 512),
        ("flash", (11, 0), 128, 256),  # Jetson Thor
        ("flash", (9, 0), 128, 128),  # H100
        ("flash", (12, 0), 128, 128),  # RTX Blackwell
        ("triton", (10, 3), 128, 128),
    ],
)
def test_flash_masks_take_256_token_blocks_on_datacenter_blackwell(
    monkeypatch: pytest.MonkeyPatch, backend: str, capability: tuple[int, int], block: int, want: int
) -> None:
    """FlashAttention-4 refuses block-sparse masks of 128-token blocks on SM100, SM103 and SM110."""
    from lerobot.policies.praxis.modeling_praxis import mask_block_size

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    assert mask_block_size(block, backend, torch.device("cuda")) == want
    assert mask_block_size(block, backend, torch.device("cpu")) == block


@pytest.mark.parametrize(
    ("capability", "flash_installed", "want"),
    [
        ((9, 0), True, "flash"),  # H100
        ((10, 0), True, "flash"),  # B200
        ((10, 3), True, "flash"),  # GB300
        ((11, 0), True, "flash"),  # Jetson Thor
        ((12, 0), True, "triton"),  # RTX PRO 6000 Blackwell
        ((12, 1), True, "triton"),  # GB10
        ((10, 0), False, "triton"),
    ],
)
def test_auto_backend_follows_the_block_masks_flash_attention_takes(
    monkeypatch: pytest.MonkeyPatch, capability: tuple[int, int], flash_installed: bool, want: str
) -> None:
    """FlashAttention-4 has no block-sparse forward on compute capability 12.x: `auto` takes `triton`."""
    from lerobot.policies.praxis import modeling_praxis

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    monkeypatch.setattr(modeling_praxis, "flash_backend_available", lambda: flash_installed)
    cuda = torch.device("cuda")
    assert modeling_praxis.resolve_attention_backend("auto", cuda) == (want, True)
    assert modeling_praxis.resolve_attention_backend("triton", cuda) == ("triton", True)
    assert modeling_praxis.resolve_attention_backend("auto", torch.device("cpu")) == ("triton", False)
    if capability[0] == 12:
        with pytest.raises(ValueError, match="no block-sparse forward"):
            modeling_praxis.resolve_attention_backend("flash", cuda)
    else:
        assert modeling_praxis.resolve_attention_backend("flash", cuda) == ("flash", True)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_to_another_device_selects_its_attention_kernels() -> None:
    """A policy built for the CPU (dense flex attention, SDPA expert) takes the GPU kernels of the
    checkpoint when moved to a GPU, and the CPU ones again when moved back."""
    from lerobot.policies.praxis.modeling_praxis import mask_block_size
    from lerobot.policies.praxis.praxis_core import layers

    policy = make_tiny_policy(seed=8)
    towers = (policy.model.backbone.encoder, policy.model.backbone.decoder)
    block = policy.config.model_config["backbone"]["attention"]["flex_block_size"]
    assert policy.attention_backend == "triton" and policy.model.action_expert.attention == "sdpa"
    policy.to("cuda")
    assert policy.attention_backend in ("flash", "triton") and policy.model.device.type == "cuda"
    if torch.cuda.get_device_capability()[0] == 12:
        assert policy.attention_backend == "triton"
    attention = [m for m in policy.model.modules() if isinstance(m, layers.Attention)]
    assert attention and all(m.backend == policy.attention_backend for m in attention)
    assert policy.model.action_expert.attention == policy.config.model_config["action_expert"]["attention"]
    gpu_block = mask_block_size(block, policy.attention_backend, policy.model.device)
    assert all(t._tf_masks.block_size == gpu_block for t in towers)
    policy.to("cpu")
    assert policy.attention_backend == "triton" and policy.model.action_expert.attention == "sdpa"
    assert all(m.backend == "triton" and m._kernel_options is None for m in attention)
    assert all(t._tf_masks.block_size == block for t in towers)


def test_a_causal_convolution_pads_in_the_autocast_dtype_with_the_same_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under autocast the padding runs in the convolution's own dtype, half the bytes of float32, and since the
    zeros it adds are exact, the output has the bits of padding in float32."""
    generator = torch.Generator().manual_seed(0)
    conv = vae.CausalConv3d(4, 6, kernel_size=3, padding=1)
    x = torch.randn(1, 4, 3, 5, 7, generator=generator)
    pad, padded = torch.nn.functional.pad, []
    monkeypatch.setattr(
        vae.F, "pad", lambda t, *args, **kwargs: padded.append(t.dtype) or pad(t, *args, **kwargs)
    )
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        out = conv(x)
        reference = torch.nn.Conv3d.forward(conv, pad(x, list(conv._pad)))
    assert padded == [torch.bfloat16]
    assert out.dtype == torch.bfloat16 and torch.equal(out, reference)


def test_vae_encoder_takes_the_whole_clip_in_one_pass() -> None:
    """The encoder is causal, so the whole clip in one pass gives the latents of the chunk-by-chunk stream."""
    torch.manual_seed(0)
    # A small encoder in float64, so that only the math is compared and not the rounding.
    encoder = vae.Encoder(dim=8, z_dim=8).double().eval()
    clip = torch.randn(1, 12, 13, 32, 32, dtype=torch.float64)
    caches = vae.Caches(vae.count_causal_convs(encoder))
    chunks = []
    with torch.no_grad():
        for i in range(1 + (clip.shape[2] - 1) // 4):
            caches.index = 0
            chunks.append(
                encoder(clip[:, :, :1] if i == 0 else clip[:, :, 1 + 4 * (i - 1) : 1 + 4 * i], caches)
            )
        whole = encoder(clip, None)
    torch.testing.assert_close(whole, torch.cat(chunks, dim=2))


def test_set_autoencoder_kernels_runs_each_norm_step_and_patch_average_of_the_encoder() -> None:
    """An export gives each norm and SiLU step and each patch average of the encoder to its compiler as one
    operation."""
    torch.manual_seed(0)
    encoder = vae.Encoder(dim=8, z_dim=8).double().eval()
    for parameter in encoder.parameters():
        torch.nn.init.normal_(parameter, std=0.3)
    clip = torch.randn(1, 12, 9, 32, 32, dtype=torch.float64)
    calls = []

    def norm_silu(x, gamma):
        calls.append(("norm", x.shape[1]))
        return torch.nn.functional.silu(
            torch.nn.functional.normalize(x, dim=1) * x.shape[1] ** 0.5 * gamma + 0.0
        )

    def avg_down(x, factor_t):
        calls.append(("average", factor_t))
        b, c, t, h, w = x.shape
        patches = x.view(b, c, t // factor_t, factor_t, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6)
        return patches.reshape(b, c * factor_t, 4, t // factor_t, h // 2, w // 2).mean(2)

    def run(kernels):
        try:
            vae.set_autoencoder_kernels(kernels)
            return encoder(clip, None)
        finally:
            vae.set_autoencoder_kernels(None)

    with torch.no_grad():
        expected = encoder(clip, None)
        torch.testing.assert_close(run(vae.AutoencoderKernels(norm_silu, avg_down)), expected)
        # 4 norms in each down block and in the middle, 1 in the head, and the average of each down block that
        # halves the pixels: with 2 time taps where it also halves the frames.
        norms = [8] * 5 + [16] * 4 + [32] * 12
        assert sorted(calls) == sorted(
            [*(("norm", c) for c in norms), ("average", 1), ("average", 2), ("average", 2)]
        )
        no_norms = run(vae.AutoencoderKernels(lambda x, gamma: torch.zeros_like(x), avg_down))
        no_averages = run(vae.AutoencoderKernels(norm_silu, lambda x, factor_t: avg_down(x, factor_t) * 0))
        assert not torch.allclose(no_norms, expected)
        assert not torch.allclose(no_averages, expected)
        torch.testing.assert_close(encoder(clip, None), expected)


@pytest.mark.parametrize(
    ("slots", "clean_past", "runs"),
    [
        # Encoder: 2 global slots, 2 noised chunks of 2 frames, the clean chunk.
        ([("global", 1, 3), ("global", 1, 5), ("noised", 4, 6), ("clean", 2, 6)], True, 4),
        # Decoder: registers and 2 noised chunks.
        ([("global", 1, 2), ("noised", 4, 6)], False, 3),
    ],
)
def test_split_attention_is_the_attention_of_the_dense_mask(
    slots: list[tuple[str, int, int]], clean_past: bool, runs: int
) -> None:
    """The split attention covers exactly the pairs of the mask, and computes the dense masked attention."""
    n = sum(frames * tokens for _, frames, tokens in slots)
    mask = teacher_forcing_mask(slots, 2, clean_past, 128, torch.device("cpu"), False)
    dense = mask.mask_mod(None, None, torch.arange(n)[:, None], torch.arange(n)[None, :])
    blocks = praxis_layers.AttentionBlocks.from_block_mask(mask)
    covered = torch.zeros(n, n, dtype=torch.bool)
    for start, end, ranges in blocks.runs:
        for begin, stop in ranges:
            covered[start:end, begin:stop] = True
    assert torch.equal(covered, dense)
    assert len(blocks.runs) == runs
    generator = torch.Generator().manual_seed(0)
    q, k, v = (torch.randn(2, h, n, 8, generator=generator, dtype=torch.float64) for h in (4, 2, 2))
    expected = praxis_layers._dense_flex_attention(q, k, v, mask, enable_gqa=True)
    torch.testing.assert_close(
        praxis_layers._split_flex_attention(q, k, v, blocks, enable_gqa=True), expected
    )


def test_split_attention_plays_the_actions_of_the_dense_attention() -> None:
    """The towers take the masks' runs in the split mode and play the dense mode's actions (float32, so that
    the two reduction orders differ only in the last bits)."""
    played = {}
    saved = praxis_layers.flex_attention_mode()
    try:
        for mode in ("dense", "split"):
            policy = make_tiny_policy(seed=6, dtype=torch.float32)
            praxis_layers.set_flex_attention_mode(mode)
            policy.reset()
            played[mode] = policy.select_action(fake_observation(0))
            masks = list(policy.model.backbone.encoder._tf_masks._entries.values())
            assert masks and all(
                isinstance(m, praxis_layers.AttentionBlocks) == (mode == "split") for m in masks
            )
    finally:
        praxis_layers.set_flex_attention_mode(saved)
    torch.testing.assert_close(played["split"], played["dense"])


def _encoder_inputs(generator: torch.Generator) -> dict:
    """A window's anchor, the played second chunk's noised latents and the first chunk's clean ones."""
    latents = tiny_praxis_config()["chunking"]["latents_per_chunk"]

    def latent(frames: int) -> torch.Tensor:
        return torch.randn(1, LATENT_CHANNELS, frames, 2, 8, generator=generator)

    return {
        "anchor": latent(1),
        "clean": latent(latents),
        "noised": latent(latents),
        "timesteps": torch.rand(1, 1, generator=generator),
        "first_chunk": 1,
    }


def test_a_padded_text_with_its_length_gives_the_encoder_outputs_of_the_unpadded_text() -> None:
    """The padded rows' keys are hidden from every attention, on the first call and the cached ones, so the
    noised tokens' outputs and the taps of the other rows are the unpadded text's (float32, up to rounding)."""
    encoder = make_tiny_policy(seed=7, dtype=torch.float32).model.backbone.encoder
    generator = torch.Generator().manual_seed(0)
    inputs = _encoder_inputs(generator)
    text = torch.randn(1, 3, TEXT_DIM, generator=generator)
    padded = torch.cat([text, torch.randn(1, 5, TEXT_DIM, generator=generator)], dim=1)
    saved = praxis_layers.flex_attention_mode()
    outs = {}
    try:
        praxis_layers.set_flex_attention_mode("split")
        with torch.no_grad():
            for name, texts, lengths in (
                ("unpadded", [text], None),
                ("padded", [padded], [torch.tensor([3])]),
            ):
                contexts = [praxis_layers.ContextCache()]
                calls = [
                    encoder.forward_chunk_causal_pair(
                        texts, **inputs, contexts=contexts, text_lengths=lengths
                    )[0]
                    for _ in range(2)
                ]
                outs[name] = calls
    finally:
        praxis_layers.set_flex_attention_mode(saved)
    for (cond, taps), (padded_cond, padded_taps) in zip(outs["unpadded"], outs["padded"], strict=True):
        torch.testing.assert_close(padded_cond, cond)
        start, n_text = taps.global_spans["text"]
        for tap, padded_tap in zip(taps.taps, padded_taps.taps, strict=True):
            kept = torch.cat([padded_tap[:, : start + n_text], padded_tap[:, start + n_text + 5 :]], dim=1)
            torch.testing.assert_close(kept, tap)


def test_a_padded_text_with_its_length_gives_the_action_velocity_of_the_unpadded_text() -> None:
    """The expert's cross attention hides the padded text rows too, so it plays the unpadded text's velocity."""
    model = make_tiny_policy(seed=8, dtype=torch.float32).model
    expert = model.action_expert
    assert expert.attention == "sdpa"
    generator = torch.Generator().manual_seed(1)
    inputs = _encoder_inputs(generator)
    frames = inputs["noised"].shape[2]
    text = torch.randn(1, 2, TEXT_DIM, generator=generator)
    padded = torch.cat([text, torch.randn(1, 4, TEXT_DIM, generator=generator)], dim=1)
    actions = torch.randn(1, frames, expert.action_patch_dim, generator=generator)
    proprio = torch.randn(1, 1, expert.embed_proprio.in_features, generator=generator)
    saved = praxis_layers.flex_attention_mode()
    velocities = []
    try:
        praxis_layers.set_flex_attention_mode("split")
        with torch.no_grad():
            for texts, lengths in (([text], None), ([padded], [torch.tensor([2])])):
                _, taps = model.backbone.encoder.forward_chunk_causal_pair(
                    texts, **inputs, text_lengths=lengths
                )[0]
                velocities.append(
                    run_expert_on_taps_k(
                        expert,
                        taps.taps,
                        taps.embeddings,
                        taps.rope_ids,
                        global_spans=taps.global_spans,
                        noised_span=taps.noised_span,
                        clean_span=taps.clean_span,
                        n_chunks=1,
                        frames_per_chunk=taps.frames_per_chunk,
                        tokens_per_frame=taps.tokens_per_frame,
                        noised_actions=actions,
                        action_t_per_chunk=torch.full((1, 1), 0.4),
                        proprio_per_chunk=proprio,
                        first_chunk=1,
                        text_bias=taps.text_bias,
                    )
                )
    finally:
        praxis_layers.set_flex_attention_mode(saved)
    torch.testing.assert_close(velocities[1], velocities[0])


DEVICES = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")),
]


# (global tokens, clean frames, noised frames, chunk size, window, include noised): the expert's cross layouts.
EXPERT_CROSS_LAYOUTS = {
    "serve: 2 noised chunks and 1 clean chunk": (4, 3, 6, 3, 9, True),
    "serve, clean frames only": (4, 3, 6, 3, 9, False),
    "2 noised chunks, short window": (4, 3, 6, 3, 1, True),
    "1 noised chunk, short window": (4, 6, 3, 3, 2, True),
    "noised = clean + 1, a partial chunk": (4, 2, 3, 2, 5, True),
    "no clean frames, a partial chunk": (4, 0, 7, 3, 7, True),
    "no key": (0, 0, 3, 3, 3, False),
}


def _expert_cross_layout(name: str) -> dict[str, int | bool]:
    n_g, n_c, n_noised, chunk, window, include_noised = EXPERT_CROSS_LAYOUTS[name]
    return {
        "num_action_tokens": n_noised,
        "num_future_per_chunk": 2,
        "chunk_size": chunk,
        "num_clean_frames": n_c,
        "num_noised_frames": n_noised,
        "tokens_per_frame": 2,
        "window_size": window,
        "num_global_tokens": n_g,
        "include_noised": include_noised,
    }


@pytest.mark.parametrize("name", list(EXPERT_CROSS_LAYOUTS))
def test_the_expert_cross_attention_blocks_are_the_runs_of_its_mask(name: str) -> None:
    """Blocks from the layout are the runs of the dense cross mask. A query without a key keeps the mask."""
    layout = _expert_cross_layout(name)
    cross, _ = build_trunk_rope_masks(**layout, device=torch.device("cpu"), block=False)
    runs = praxis_layers.AttentionBlocks.from_mask(cross)
    blocks = trunk_cross_attention_blocks(**layout)
    if name == "no key":
        assert blocks is None and not runs.runs[0][2]
    else:
        assert blocks == runs


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name", [name for name in EXPERT_CROSS_LAYOUTS if name != "no key"])
def test_the_split_expert_cross_attention_computes_the_masked_attention(
    name: str, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the split mode the expert's cross attention runs one unmasked SDPA per distinct set of attended keys
    and gives the masked attention's output (float64, so that the two forms differ only in the last bits)."""
    layout = _expert_cross_layout(name)
    n_g, n_c, n_noised = layout["num_global_tokens"], layout["num_clean_frames"], layout["num_noised_frames"]
    head_dim = int(EXPERT_TRUNK_ROPE["dim"])
    torch.manual_seed(0)
    expert = (
        ActionExpert(
            action_patch_dim=4,
            proprio_patch_dim=3,
            trunk_dim=16,
            dim=2 * head_dim,
            num_layers=2,
            num_heads=2,
            head_dim=head_dim,
            num_future_per_chunk=layout["num_future_per_chunk"],
            clean_only_conditioning=not layout["include_noised"],
            rope=dict(EXPERT_TRUNK_ROPE),
        )
        .double()
        .to(device)
    )
    generator = torch.Generator().manual_seed(0)
    kv_len = n_g + (n_c + n_noised) * layout["tokens_per_frame"]
    inputs = {
        "noised_action_latents": torch.randn(1, n_noised, 4, generator=generator, dtype=torch.float64).to(
            device
        ),
        "action_timesteps": torch.rand(1, generator=generator, dtype=torch.float64).to(device),
        "trunk_features": [
            torch.randn(1, kv_len - n_g, 16, generator=generator, dtype=torch.float64).to(device)
        ],
        "global_tokens": torch.randn(1, n_g, 16, generator=generator, dtype=torch.float64).to(device),
        "proprio_latents": torch.randn(1, n_noised, 3, generator=generator, dtype=torch.float64).to(device),
        "kv_rope_ids": (torch.arange(kv_len)[None] * 3).to(device),
        **{k: layout[k] for k in ("chunk_size", "num_clean_frames", "num_noised_frames", "tokens_per_frame")},
        "window_size": layout["window_size"],
    }
    sdpa = torch.nn.functional.scaled_dot_product_attention
    calls: list[tuple[bool, int, int]] = []

    def recorded(q, k, v, attn_mask=None, **kwargs):
        calls.append((attn_mask is not None, q.shape[-2], k.shape[-2]))
        return sdpa(q, k, v, attn_mask=attn_mask, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", recorded)
    out, cross_calls = {}, {}
    saved = praxis_layers.flex_attention_mode()
    try:
        for mode in ("dense", "split"):
            praxis_layers.set_flex_attention_mode(mode)
            calls.clear()
            with torch.no_grad():
                out[mode] = expert.forward_trunk_rope(**inputs)
            cross_calls[mode] = calls[:-1]  # the last call is the self-attention layer's
    finally:
        praxis_layers.set_flex_attention_mode(saved)
    torch.testing.assert_close(out["split"], out["dense"])
    blocks = trunk_cross_attention_blocks(**layout)
    assert blocks is not None
    q_len = blocks.runs[-1][1]
    groups: dict = {}
    for start, end, ranges in blocks.runs:
        groups[ranges] = groups.get(ranges, 0) + end - start
    assert cross_calls["dense"] == [(True, q_len, kv_len)]
    expected = [(False, rows, sum(end - start for start, end in ranges)) for ranges, rows in groups.items()]
    assert cross_calls["split"] == expected


def _count_grouped_mm(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count the grouped GEMMs from now on: one entry per call."""
    calls: list[int] = []
    grouped_mm = torch._grouped_mm

    def counted(*args, **kwargs):
        calls.append(1)
        return grouped_mm(*args, **kwargs)

    monkeypatch.setattr(torch, "_grouped_mm", counted)
    return calls


def _randn(generator: torch.Generator, *shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=generator).to(torch.bfloat16)


@pytest.mark.parametrize("device", DEVICES)
def test_moe_forward_pair_gives_each_input_the_bits_of_forward(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Each input keeps its own token chunks of 40. Chunk k of both inputs runs one pair of grouped GEMMs."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn.to(device)
    generator = torch.Generator().manual_seed(0)
    xs = [_randn(generator, 1, n, 64).to(device) for n in (90, 30)]
    calls = _count_grouped_mm(monkeypatch)
    with torch.no_grad():
        alone = [ffn(x) for x in xs]
        assert len(calls) == 2 * (3 + 1)
        paired = ffn.forward_pair(xs)
    assert len(calls) == 2 * (3 + 1) + 2 * 3
    assert all(torch.equal(a, b) for a, b in zip(alone, paired, strict=True))


def test_moe_forward_pair_sorts_keys_that_torch_tensorrt_traces_to_topk() -> None:
    """Torch-TensorRT converts the expert sort only when it can trace its keys to ``torch.topk``. Otherwise
    the sort runs outside TensorRT and splits the engine, and each part holds its own copy of the experts'
    weights."""
    passes = pytest.importorskip(
        "torch_tensorrt.dynamo.lowering.passes.annotate_sort_num_keys",
        reason="the pass that counts the sort's keys comes with pytorch/TensorRT#5020",
    )
    from torch_tensorrt.dynamo import CompilationSettings

    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    generator = torch.Generator().manual_seed(0)
    xs = tuple(_randn(generator, 1, n, 64) for n in (30, 10))  # one token chunk of 40 each

    class Pair(torch.nn.Module):
        def forward(self, *xs: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return tuple(ffn.forward_pair(list(xs)))

    with torch.no_grad():
        graph = torch.export.export(Pair(), xs).run_decompositions().module()
    passes.annotate_sort_num_keys(graph, CompilationSettings())
    sorts = [node for node in graph.graph.nodes if node.target == torch.ops.aten.sort.stable]
    assert len(sorts) == 1 and sorts[0].meta.get("_num_sort_keys") == ffn.num_experts


@pytest.mark.parametrize("device", DEVICES)
def test_the_encoder_runs_both_captions_through_one_pass_of_the_routed_experts(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Each text gets the bits of ``forward_chunk_causal``, with half the grouped GEMMs."""
    encoder = make_tiny_policy().model.backbone.encoder.to(device)
    generator = torch.Generator().manual_seed(0)
    texts = [_randn(generator, 1, 3, TEXT_DIM).to(device), _randn(generator, 1, 1, TEXT_DIM).to(device)]
    anchor, clean, noised = (_randn(generator, 1, 192, frames, 1, 4).to(device) for frames in (1, 3, 6))
    timesteps = _randn(generator, 1, 2).to(device)
    calls = _count_grouped_mm(monkeypatch)
    with torch.no_grad():
        alone = [encoder.forward_chunk_causal(text, anchor, clean, noised, timesteps) for text in texts]
        n_alone = len(calls)
        paired = encoder.forward_chunk_causal_pair(texts, anchor, clean, noised, timesteps)
    assert len(calls) - n_alone == n_alone // 2 > 0
    for (cond, taps), (cond_paired, taps_paired) in zip(alone, paired, strict=True):
        assert torch.equal(cond, cond_paired)
        assert all(torch.equal(a, b) for a, b in zip(taps.taps, taps_paired.taps, strict=True))


@pytest.mark.parametrize("device", DEVICES)
def test_the_decoder_gives_each_window_of_a_batch_its_velocity_alone(device: str) -> None:
    """The guided and the unguided pass of a step can run the decoder tower as one batch."""
    decoder = make_tiny_policy().model.backbone.decoder.to(device)
    generator = torch.Generator().manual_seed(0)
    dim = decoder.registers.size(-1)
    noised = _randn(generator, 1, 192, 6, 2, 3).to(device)
    conds = [_randn(generator, 1, 6, 2, 3, dim).to(device) for _ in range(2)]
    timesteps = _randn(generator, 1, 2).to(device)
    with torch.no_grad():
        alone = [decoder.forward_chunk_causal(noised, cond, timesteps) for cond in conds]
        batch = decoder.forward_chunk_causal(
            noised.expand(2, -1, -1, -1, -1), torch.cat(conds), timesteps.expand(2, -1)
        )
    for velocity, batched in zip(alone, batch.split(1), strict=True):
        torch.testing.assert_close(batched, velocity)


def test_a_chunk_without_the_noised_chunks_before_it_gets_its_whole_window_outputs() -> None:
    """No other token attends a noised chunk, so with the noised chunk before the last left out, the last one gets
    the encoder output, the taps and the action velocity of the whole window (float32: the attention sums in
    another order)."""
    model = make_tiny_policy(seed=6, dtype=torch.float32).model
    expert = model.action_expert
    generator = torch.Generator().manual_seed(0)
    text = torch.randn(1, 3, TEXT_DIM, generator=generator)
    anchor, clean, noised = (torch.randn(1, 192, frames, 1, 4, generator=generator) for frames in (1, 3, 6))
    timesteps = torch.rand(1, 2, generator=generator)
    actions = torch.randn(1, 6, expert.action_patch_dim, generator=generator)
    proprio = torch.randn(1, 2, expert.embed_proprio.in_features, generator=generator)

    def run(first_chunk: int) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        ((cond, taps),) = model.backbone.encoder.forward_chunk_causal_pair(
            [text],
            anchor,
            clean,
            noised[:, :, 3 * first_chunk :],
            timesteps[:, first_chunk:],
            first_chunk=first_chunk,
        )
        start, length = taps.noised_span
        velocity = run_expert_on_taps_k(
            expert,
            taps.taps,
            taps.embeddings,
            taps.rope_ids,
            global_spans=taps.global_spans,
            noised_span=taps.noised_span,
            clean_span=taps.clean_span,
            n_chunks=taps.n_chunks,
            frames_per_chunk=taps.frames_per_chunk,
            tokens_per_frame=taps.tokens_per_frame,
            noised_actions=actions[:, 3 * first_chunk :],
            action_t_per_chunk=timesteps[:, first_chunk:],
            proprio_per_chunk=proprio[:, first_chunk:],
            first_chunk=first_chunk,
        )
        # The last chunk's rows of the taps: 3 frames of 4 tokens.
        return (
            cond[:, -3:],
            [tap[:, start + length - 12 : start + length] for tap in taps.taps],
            velocity[:, -3:],
        )

    with torch.no_grad():
        whole, alone = run(0), run(1)
    torch.testing.assert_close(alone[0], whole[0])
    for tap_alone, tap_whole in zip(alone[1], whole[1], strict=True):
        torch.testing.assert_close(tap_alone, tap_whole)
    torch.testing.assert_close(alone[2], whole[2])


def test_with_more_action_steps_each_reads_the_taps_of_its_video_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """3 video steps and 8 action steps with a guided video: the backbone runs each step for both captions, and
    action step j runs the expert on the task caption's taps of video step min(2, 3 j // 8), at the time of j on a
    grid of 8 steps."""
    model = make_tiny_policy(seed=6, dtype=torch.float32).model
    expert = model.action_expert
    generator = torch.Generator().manual_seed(0)
    taps_of_call: list[object] = []
    expert_calls: list[tuple[int, float]] = []
    forward = model.backbone.forward_chunk_causal
    run_expert = praxis_model.run_expert_on_taps_k

    def backbone(*args, **kwargs):
        out = forward(*args, **kwargs)
        taps_of_call.append(out.taps.taps)
        return out

    def run_expert_counted(expert, taps, *args, **kwargs):
        call = next(i for i, call_taps in enumerate(taps_of_call) if call_taps is taps)
        expert_calls.append((call, float(kwargs["action_t_per_chunk"][0, 0])))
        return run_expert(expert, taps, *args, **kwargs)

    monkeypatch.setattr(model.backbone, "forward_chunk_causal", backbone)
    monkeypatch.setattr(praxis_model, "run_expert_on_taps_k", run_expert_counted)
    settings = praxis_model.SamplerSettings(num_steps=3, action_steps=8, cfg_video_scale=2.0, t_shift=1.0)
    model.sample_window_joint(
        torch.randn(1, 3, TEXT_DIM, generator=generator),
        torch.randn(1, 1, TEXT_DIM, generator=generator),
        torch.randn(1, 192, 1, 1, 4, generator=generator),
        [],
        torch.randn(1, 1, expert.embed_proprio.in_features, generator=generator),
        seed=0,
        settings=settings,
    )
    assert len(taps_of_call) == 2 * 3
    times = window_time_grid(8, 1.0)
    # The task caption's call of each video step comes first.
    assert expert_calls == [(2 * min(2, 3 * j // 8), pytest.approx(times[j])) for j in range(8)]


def test_with_more_action_steps_the_sampler_traces_each_pass() -> None:
    """The trace names of the default sampler, with one action velocity per action step and pass, each after the
    marker of its pass and the action clock."""
    model = make_tiny_policy(seed=6, dtype=torch.float32).model
    generator = torch.Generator().manual_seed(0)
    trace: list[tuple[str, object]] = []
    settings = praxis_model.SamplerSettings(
        num_steps=3, action_steps=8, cfg_scale=2.0, cfg_video_scale=2.0, t_shift=1.0
    )
    model.sample_window_joint(
        torch.randn(1, 3, TEXT_DIM, generator=generator),
        torch.randn(1, 1, TEXT_DIM, generator=generator),
        torch.randn(1, 192, 1, 1, 4, generator=generator),
        [],
        torch.randn(1, 1, model.action_expert.embed_proprio.in_features, generator=generator),
        seed=0,
        settings=settings,
        trace=lambda name, tensor: trace.append((name, tensor.tolist())),
    )
    names = [name for name, _ in trace]
    assert names.count("velocity.out.video") == 2 * 3
    assert names.count("cfg_combine.video.out") == 3
    assert names.count("velocity.out.action") == 2 * 8 and names.count("cfg_combine.action.out") == 8
    times = window_time_grid(8, 1.0)
    assert [trace[i - 2 : i] for i, name in enumerate(names) if name == "velocity.in.xt_a"] == [
        [("pass.marker", [min(2, 3 * j // 8), kind]), ("velocity.in.t_a", pytest.approx(times[j]))]
        for j in range(8)
        for kind in (0, 1)
    ]


def test_with_more_action_steps_the_actions_take_an_euler_step_on_the_action_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With an action velocity equal to the action clock, the actions end at the Euler sum over the grid of 8."""
    model = make_tiny_policy(seed=6, dtype=torch.float32).model
    generator = torch.Generator().manual_seed(0)
    trace: dict[str, list[torch.Tensor]] = {}

    def run_expert_at_its_clock(expert, taps, *args, **kwargs):
        return torch.full_like(kwargs["noised_actions"], float(kwargs["action_t_per_chunk"][0, 0]))

    monkeypatch.setattr(praxis_model, "run_expert_on_taps_k", run_expert_at_its_clock)
    model.sample_window_joint(
        torch.randn(1, 3, TEXT_DIM, generator=generator),
        None,
        torch.randn(1, 192, 1, 1, 4, generator=generator),
        [],
        torch.randn(1, 1, model.action_expert.embed_proprio.in_features, generator=generator),
        seed=0,
        settings=praxis_model.SamplerSettings(num_steps=3, action_steps=8, cfg_video_scale=1.0, t_shift=1.0),
        trace=lambda name, tensor: trace.setdefault(name, []).append(tensor.clone()),
    )
    times = window_time_grid(8, 1.0)
    moved = sum((times[j + 1] - times[j]) * times[j] for j in range(8))
    torch.testing.assert_close(trace["out.action"][0], trace["velocity.in.xt_a"][0] + moved)


def test_sampler_settings_refuse_fewer_action_steps_than_steps() -> None:
    with pytest.raises(ValueError, match="action_steps >= num_steps=4"):
        praxis_model.SamplerSettings(num_steps=4, action_steps=3)


def test_the_encoder_context_cache_runs_only_the_noised_tokens_after_the_first_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With a context cache per text, the later calls of a window run the core on the noised tokens alone and
    give the outputs and the taps of the whole sequence (float32: the forms differ only in the last bits)."""
    encoder = make_tiny_policy(seed=6, dtype=torch.float32).model.backbone.encoder
    generator = torch.Generator().manual_seed(0)
    texts = [torch.randn(1, n, TEXT_DIM, generator=generator) for n in (3, 1)]
    anchor, clean = (torch.randn(1, 192, frames, 1, 4, generator=generator) for frames in (1, 3))
    noised = [torch.randn(1, 192, 6, 1, 4, generator=generator) for _ in range(3)]
    steps = [(video, torch.rand(1, 2, generator=generator)) for video in noised]
    rows: list[list[int]] = []
    forward_pair = encoder.core.forward_pair

    def counted(xs, *args, **kwargs):
        rows.append([x.size(1) for x in xs])
        return forward_pair(xs, *args, **kwargs)

    monkeypatch.setattr(encoder.core, "forward_pair", counted)
    saved = praxis_layers.flex_attention_mode()
    try:
        praxis_layers.set_flex_attention_mode("split")
        contexts = [praxis_layers.ContextCache() for _ in texts]
        with torch.no_grad():
            for video, timesteps in steps:
                whole = encoder.forward_chunk_causal_pair(texts, anchor, clean, video, timesteps)
                cached = encoder.forward_chunk_causal_pair(
                    texts, anchor, clean, video, timesteps, contexts=contexts
                )
                for (cond, taps), (cond_cached, taps_cached) in zip(whole, cached, strict=True):
                    torch.testing.assert_close(cond_cached, cond)
                    for tap, tap_cached in zip(taps.taps, taps_cached.taps, strict=True):
                        torch.testing.assert_close(tap_cached, tap)
    finally:
        praxis_layers.set_flex_attention_mode(saved)
    noised_tokens = 6 * 1 * 4
    assert rows[1::2] == [rows[0], [noised_tokens] * 2, [noised_tokens] * 2]


def test_with_gradients_the_decoder_modulators_keep_the_full_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """With gradients on, as in training, the decoder's output and gradients are the bits of the full-row modulation
    written out below, and each modulator maps one row per latent token: backward never sums a patch's gradients in
    compact rows."""
    decoder = make_tiny_policy().model.backbone.decoder
    generator = torch.Generator().manual_seed(0)
    (ph, pw), n_reg, dim = decoder.patch_size, decoder.registers.size(1), decoder.registers.size(-1)
    frames, height, width = 6, 2, 3
    cond = _randn(generator, 1, frames, height, width, dim)
    noised = _randn(generator, 1, 192, frames, height, width)
    timesteps = _randn(generator, 1, 2)
    leaves: list[torch.Tensor] = []

    def run() -> tuple[torch.Tensor, list[torch.Tensor]]:
        decoder.zero_grad(set_to_none=True)
        leaves.append(cond.clone().requires_grad_())
        out = decoder.forward_chunk_causal(noised, leaves[-1], timesteps)
        out.square().sum().backward()
        return out.detach(), [leaves[-1].grad, *(p.grad for p in decoder.parameters() if p.grad is not None)]

    rows: list[int] = []
    hooks = [
        modulator.register_forward_hook(lambda module, args, out: rows.append(args[0].size(1)))
        for modulator in decoder.core.modulators
    ]
    out, grads = run()
    for hook in hooks:
        hook.remove()
    core_forward = decoder.core.forward

    def full_rows(x, rope_idx, x_mod, *args, **kwargs):
        # The modulation before the compact rows: zero rows for the registers, each conditioning row over its patch.
        up = (
            leaves[-1][:, :, :, None, :, None, :]
            .expand(1, frames, height, ph, width, pw, dim)
            .reshape(1, -1, dim)
        )
        full = torch.cat([torch.zeros(1, n_reg, dim, dtype=up.dtype), up], dim=1)
        return core_forward(x, rope_idx, full, *args, **kwargs)

    monkeypatch.setattr(decoder.core, "forward", full_rows)
    ref_out, ref_grads = run()
    assert torch.equal(out, ref_out)
    assert len(grads) == len(ref_grads) > 1
    assert all(torch.equal(g, r) for g, r in zip(grads, ref_grads, strict=True))
    assert rows == [n_reg + frames * height * ph * width * pw] * len(decoder.core.modulators)


@pytest.mark.parametrize("device", DEVICES)
def test_the_decoder_modulators_map_one_row_per_conditioning_token(
    monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    """Each block's modulator maps the registers' rows and one row per conditioning token, not one per latent
    token of its patch, and the decoder gives the bits of the modulation of the expanded rows."""
    decoder = make_tiny_policy().model.backbone.decoder.to(device)
    generator = torch.Generator().manual_seed(0)
    (ph, pw), n_reg, dim = decoder.patch_size, decoder.registers.size(1), decoder.registers.size(-1)
    frames, height, width = 6, 2, 3
    cond = _randn(generator, 1, frames, height, width, dim).to(device)
    noised = _randn(generator, 1, 192, frames, height, width).to(device)
    timesteps = _randn(generator, 1, 2).to(device)
    rows: list[int] = []
    for modulator in decoder.core.modulators:
        modulator.register_forward_hook(lambda module, args, out: rows.append(args[0].size(1)))
    x_mods: list[praxis_layers.PatchRows] = []
    core_forward = decoder.core.forward

    def core(x, rope_idx, x_mod, *args, expand=False, **kwargs):
        x_mods.append(x_mod)
        return core_forward(x, rope_idx, x_mod.expand(x_mod.rows) if expand else x_mod, *args, **kwargs)

    with torch.no_grad():
        monkeypatch.setattr(decoder.core, "forward", core)
        compact = decoder.forward_chunk_causal(noised, cond, timesteps)
        assert rows == [n_reg + frames * height * width] * len(decoder.core.modulators)
        monkeypatch.setattr(
            decoder.core, "forward", lambda *args, **kwargs: core(*args, expand=True, **kwargs)
        )
        expanded = decoder.forward_chunk_causal(noised, cond, timesteps)
    assert torch.equal(compact, expanded)
    up = cond[:, :, :, None, :, None, :].expand(1, frames, height, ph, width, pw, dim).reshape(1, -1, dim)
    full = torch.cat([torch.zeros(1, n_reg, dim, dtype=cond.dtype, device=device), up], dim=1)
    assert torch.equal(x_mods[0].expand(x_mods[0].rows), full)


def test_float8_experts_multiply_rows_and_banks_rounded_to_float8() -> None:
    """`RoutedExperts.to_float8` keeps float8 banks with each output column's values next to each other and a scale
    per expert and output column, whose largest magnitude is 448, and each grouped GEMM then multiplies rows rounded
    the same way, per row."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    generator = torch.Generator().manual_seed(0)
    x = _randn(generator, 1, 90, 64)
    banks = [ffn.routed.gate_up_weight.detach().clone(), ffn.routed.down_weight.detach().clone()]
    with torch.no_grad():
        unquantized = ffn(x)
        ffn.routed.to_float8()
        quantized = ffn(x)
    gate_up, down = ffn.routed.banks()
    for bank, weight in zip((gate_up, down), banks, strict=True):
        assert bank.data.dtype == torch.float8_e4m3fn and bank.data.is_contiguous()
        assert bank.data.shape == weight.transpose(1, 2).shape
        assert torch.equal(
            bank.data.float().abs().amax(dim=2), torch.full_like(bank.scale, praxis_layers.FLOAT8_MAX)
        )
        dequantized = bank.data.float().transpose(1, 2) * bank.scale[:, None]
        assert (dequantized - weight.float()).norm() / weight.float().norm() < 0.05

    def rounded(rows: torch.Tensor) -> torch.Tensor:
        scale = rows.float().abs().amax(dim=1, keepdim=True) / praxis_layers.FLOAT8_MAX
        return (rows.float() / scale).to(torch.float8_e4m3fn).float() * scale

    rows = _randn(generator, 24, 64)
    index = torch.randperm(24, generator=generator)[:20]
    offsets = torch.tensor([5, 5, 12, 20] + [20] * (gate_up.data.shape[0] - 4), dtype=torch.int32)
    expected = []
    for e, (start, end) in enumerate(zip([0, *offsets[:-1].tolist()], offsets.tolist(), strict=True)):
        hidden = rounded(rows[index[start:end]]) @ (gate_up.data[e].float().T * gate_up.scale[e])
        gate, up = hidden.to(torch.bfloat16).chunk(2, dim=-1)
        hidden = (torch.nn.functional.silu(gate) * up).float()
        expected.append(rounded(hidden) @ (down.data[e].float().T * down.scale[e]))
    out = praxis_layers._float8_experts(rows, index, gate_up, down, offsets)
    torch.testing.assert_close(out, torch.cat(expected).to(torch.bfloat16), rtol=2**-7, atol=1e-6)
    # The float8 experts ran, and moved the layer by about what float8 rounding does.
    assert not torch.equal(quantized, unquantized)
    assert (quantized - unquantized).float().norm() / unquantized.float().norm() < 0.1


def test_nvfp4_codes_round_to_the_nearest_value_with_ties_to_even() -> None:
    """FP4 e2m1 holds 0, 0.5, 1, 1.5, 2, 3, 4 and 6; a value halfway between two goes to the one with the even code,
    as the original implementation's NVFP4 packing rounds."""
    v = torch.tensor([0.25, 0.26, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 5.1, 6.0, -0.75, -0.0, -0.1])
    codes = praxis_layers._e2m1_codes(v)
    values = torch.tensor(praxis_layers._E2M1_VALUES)[codes.long()]
    assert values.tolist() == [0.0, 0.5, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0, -1.0, 0.0, 0.0]
    assert codes[-2:].tolist() == [8, 8]


def test_nvfp4_experts_round_banks_and_rows_as_the_original_nvfp4_inference() -> None:
    """`RoutedExperts.to_nvfp4` keeps NVFP4 banks: FP4 codes, a float8 scale per 16 values along K and a float32
    global scale per expert, its largest magnitude over 2688. Each grouped GEMM multiplies rows rounded the same way,
    with a global scale per segment of rows, and the result is rescaled by both global scales."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    generator = torch.Generator().manual_seed(0)
    x = _randn(generator, 1, 90, 64)
    banks = [ffn.routed.gate_up_weight.detach().clone(), ffn.routed.down_weight.detach().clone()]
    with torch.no_grad():
        unquantized = ffn(x)
        ffn.routed.to_nvfp4()
        quantized = ffn(x)
    gate_up, down = ffn.routed.banks()
    for bank, weight in zip((gate_up, down), banks, strict=True):
        e, k, n = weight.shape
        assert bank.codes.shape == (e, n, k // 8) and bank.codes.dtype == torch.int32
        assert bank.scales.shape == (e, n, k // 16) and bank.scales.dtype == torch.float8_e4m3fn
        largest = weight.abs().amax(dim=(1, 2)).to(torch.bfloat16).float()
        assert torch.equal(bank.global_scale, largest * (1.0 / 2688.0))
        dequantized = (
            praxis_layers._nvfp4_dequantize(bank.codes, bank.scales) * bank.global_scale[:, None, None]
        )
        assert (dequantized.transpose(1, 2) - weight.float()).norm() / weight.float().norm() < 0.15

    def rounded(rows: torch.Tensor) -> torch.Tensor:
        # One global scale for all these rows: the largest magnitude over 2688 in bfloat16, then per block of 16.
        g = rows.float().abs().amax().to(torch.bfloat16).float() * (1.0 / 2688.0)
        blocks = rows.float().reshape(rows.shape[0], -1, 16)
        scale = (blocks.abs().amax(dim=2, keepdim=True) * (1.0 / 6.0) / g).clamp(2.0**-6, 448.0)
        scale = scale.to(torch.float8_e4m3fn).float()
        values = torch.tensor(praxis_layers._E2M1_VALUES)
        codes = praxis_layers._e2m1_codes((blocks * ((1.0 / g) / scale)).clamp(-6.0, 6.0))
        return (values[codes.long()] * scale).reshape(rows.shape), g

    rows = _randn(generator, 24, 64)
    index = torch.randperm(24, generator=generator)[:20]
    offsets = torch.tensor([5, 5, 12, 20] + [20] * (gate_up.codes.shape[0] - 4), dtype=torch.int32)
    # One segment per expert.
    expected = []
    for e, (start, end) in enumerate(zip([0, *offsets[:-1].tolist()], offsets.tolist(), strict=True)):
        if end == start:
            continue
        a, g = rounded(rows[index[start:end]])
        w = praxis_layers._nvfp4_dequantize(gate_up.codes[e], gate_up.scales[e])
        hidden = (a @ w.T).to(torch.bfloat16).float() * (g * gate_up.global_scale[e]).to(
            torch.bfloat16
        ).float()
        gate, up = hidden.to(torch.bfloat16).chunk(2, dim=-1)
        a, g = rounded(torch.nn.functional.silu(gate) * up)
        w = praxis_layers._nvfp4_dequantize(down.codes[e], down.scales[e])
        out = (a @ w.T).to(torch.bfloat16).float() * (g * down.global_scale[e]).to(torch.bfloat16).float()
        expected.append(out.to(torch.bfloat16))
    out = praxis_layers._nvfp4_experts(rows, index, offsets, gate_up, down, offsets)
    torch.testing.assert_close(out, torch.cat(expected), rtol=2**-7, atol=1e-6)
    # The NVFP4 experts ran, and moved the layer by about what 4-bit rounding does.
    assert not torch.equal(quantized, unquantized)
    assert (quantized - unquantized).float().norm() / unquantized.float().norm() < 0.3


def test_nvfp4_experts_give_each_chunk_its_own_global_scales() -> None:
    """The chunks that share the grouped GEMMs round their rows with their own global scales, so each chunk's sum has
    the bits of the chunk run alone, as the original implementation's paired dispatch keeps them."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    ffn.routed.to_nvfp4()
    generator = torch.Generator().manual_seed(1)
    # The second chunk's rows are 50 times larger, so a scale shared with them would wipe out the first chunk's.
    x = torch.cat([_randn(generator, 30, 64), 50 * _randn(generator, 25, 64)])
    top_idx = torch.randint(0, ffn.num_experts, (55, ffn.top_k), generator=generator)
    top_idx[:, 1] = (top_idx[:, 0] + 1) % ffn.num_experts
    gate = torch.rand(55, ffn.top_k, generator=generator).to(torch.bfloat16)
    banks = ffn.routed.banks()
    together = praxis_layers._routed_chunk_group(x, top_idx, gate, [30, 25], *banks, 2.5)
    for chunk, (start, end) in zip(together, ((0, 30), (30, 55)), strict=True):
        alone = praxis_layers._routed_chunk_group(
            x[start:end], top_idx[start:end], gate[start:end], [end - start], *banks, 2.5
        )
        assert torch.equal(chunk, alone[0])


def test_nvfp4_experts_run_their_bfloat16_steps_with_the_exports_kernels() -> None:
    """An export gives the NVFP4 steps to its compiler as single operations (`set_nvfp4_kernels`): they get the bank
    as it is stored, the hidden rows' global scales come from the largest magnitudes the gate|up step returns (any
    groups of each row's columns), and float32 keeps the PyTorch sides."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    ffn.routed.to_nvfp4()
    gate_up, down = ffn.routed.banks()
    generator = torch.Generator().manual_seed(0)
    rows = _randn(generator, 24, 64)
    index = torch.randperm(24, generator=generator)[:20]
    offsets = torch.tensor([5, 5, 12, 20] + [20] * (gate_up.codes.shape[0] - 4), dtype=torch.int32)
    segment_ends = torch.tensor(
        [3, 5, 5, 9, 12, 20] + [20] * (2 * gate_up.codes.shape[0] - 6), dtype=torch.int32
    )
    calls = []

    def gate_up_step(codes, scales, bank, offs, row_global):
        calls.append(bank)
        hidden, _ = praxis_layers._nvfp4_gate_up(codes, scales, bank, offs, row_global, torch.bfloat16)
        # The largest magnitudes of two groups of columns per row, as a kernel's programs return them.
        return hidden, hidden.abs().unflatten(1, (2, -1)).amax(dim=2)

    def down_step(codes, scales, bank, offs, row_global):
        calls.append(bank)
        return praxis_layers._nvfp4_down(codes, scales, bank, offs, row_global, torch.bfloat16)

    kernels = praxis_layers.Nvfp4Kernels(
        praxis_layers._nvfp4_row_globals, praxis_layers._nvfp4_rows, gate_up_step, down_step
    )
    expected = {
        dtype: praxis_layers._nvfp4_experts(rows.to(dtype), index, segment_ends, gate_up, down, offsets)
        for dtype in (torch.bfloat16, torch.float32)
    }
    praxis_layers.set_nvfp4_kernels(kernels)
    try:
        for dtype in (torch.float32, torch.bfloat16):
            out = praxis_layers._nvfp4_experts(rows.to(dtype), index, segment_ends, gate_up, down, offsets)
            assert torch.equal(out, expected[dtype])
    finally:
        praxis_layers.set_nvfp4_kernels(None)
    assert len(calls) == 2 and calls[0] is gate_up and calls[1] is down


def test_float8_experts_run_their_bfloat16_grouped_gemms_with_the_exports_kernel() -> None:
    """An export gives each bfloat16 grouped GEMM of the float8 experts to its compiler as one operation
    (`set_float8_grouped_mm`): it gets the float8 bank as it is stored, and float32 keeps the PyTorch side."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    ffn.routed.to_float8()
    gate_up, down = ffn.routed.banks()
    generator = torch.Generator().manual_seed(0)
    rows = _randn(generator, 24, 64)
    index = torch.randperm(24, generator=generator)[:20]
    offsets = torch.tensor([5, 5, 12, 20] + [20] * (gate_up.data.shape[0] - 4), dtype=torch.int32)
    banks = []

    def grouped_mm(rows, rows_scale, data, scale, offsets):
        banks.append(data)
        return praxis_layers._float8_grouped_mm_pytorch(
            rows, rows_scale, data, scale, offsets, torch.bfloat16
        )

    expected = {
        dtype: praxis_layers._float8_experts(rows.to(dtype), index, gate_up, down, offsets)
        for dtype in (torch.bfloat16, torch.float32)
    }
    praxis_layers.set_float8_grouped_mm(grouped_mm)
    try:
        for dtype in (torch.float32, torch.bfloat16):
            out = praxis_layers._float8_experts(rows.to(dtype), index, gate_up, down, offsets)
            assert torch.equal(out, expected[dtype])
    finally:
        praxis_layers.set_float8_grouped_mm(None)
    assert len(banks) == 2 and banks[0] is gate_up.data and banks[1] is down.data


def test_float8_experts_run_their_gather_gate_up_and_swiglu_with_the_exports_kernel() -> None:
    """An export gives the gather of the float8 rows, the gate and up products and the SwiGLU to its compiler as one
    operation (`set_float8_gate_up`): it gets each token's float8 row once, and float32 keeps the PyTorch side."""
    ffn = make_tiny_policy().model.backbone.encoder.core.blocks[1].ffn
    ffn.routed.to_float8()
    gate_up, down = ffn.routed.banks()
    generator = torch.Generator().manual_seed(0)
    rows = _randn(generator, 24, 64)
    index = torch.randperm(24, generator=generator)[:20]
    offsets = torch.tensor([5, 5, 12, 20] + [20] * (gate_up.data.shape[0] - 4), dtype=torch.int32)
    calls = []

    def fused(tokens, tokens_scale, index, data, scale, offsets, silu=torch.nn.functional.silu):
        calls.append((tuple(tokens.shape), data is gate_up.data))
        out = praxis_layers._float8_grouped_mm_pytorch(
            tokens[index], tokens_scale[index], data, scale, offsets, torch.bfloat16
        )
        gate, up = out.chunk(2, dim=-1)
        return silu(gate) * up

    expected = {
        dtype: praxis_layers._float8_experts(rows.to(dtype), index, gate_up, down, offsets)
        for dtype in (torch.bfloat16, torch.float32)
    }
    try:
        praxis_layers.set_float8_gate_up(fused)
        for dtype in (torch.float32, torch.bfloat16):
            out = praxis_layers._float8_experts(rows.to(dtype), index, gate_up, down, offsets)
            assert torch.equal(out, expected[dtype])
        praxis_layers.set_float8_gate_up(lambda *args: fused(*args, silu=lambda gate: gate))
        wrong = praxis_layers._float8_experts(rows.to(torch.bfloat16), index, gate_up, down, offsets)
    finally:
        praxis_layers.set_float8_gate_up(None)
    assert not torch.equal(wrong, expected[torch.bfloat16])
    # Only bfloat16 runs it, with each of the 24 tokens rounded once.
    assert calls == [((24, 64), True), ((24, 64), True)]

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

"""pi0's own chain parts, on a tiny pi0 built in this process."""

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.policies.pi0 import export_pi0  # noqa: E402
from lerobot.policies.pi05 import export_pi05  # noqa: E402
from tests.export.recipe_config import export_config  # noqa: E402
from tests.export.tiny_pi0 import save_checkpoint, use_tiny_pi0  # noqa: E402


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("pi0")
    with pytest.MonkeyPatch.context() as patch:
        save_checkpoint(folder / "checkpoint", patch)
    return folder / "checkpoint"


@pytest.fixture
def recipe_config(checkpoint, monkeypatch):
    """What `lerobot-export` hands the recipe."""
    use_tiny_pi0(monkeypatch)
    policy = PreTrainedConfig.from_pretrained(checkpoint)
    return export_config("pick up the cube", policy=policy, max_task_tokens=None)


def test_a_bfloat16_chain_computes_as_the_policy(recipe_config, monkeypatch):
    """A bfloat16 pi0's parts run with the dtypes of their weights and pass the export's own check."""
    recipe_config.policy.dtype = torch.bfloat16
    # Where the policy does not fit in float32, the chain is compared with it in bfloat16.
    monkeypatch.setattr(export_pi05, "whole_policy_fits", lambda *args, float32=False: not float32)
    # The export's own tolerance, since none tighter holds: over 8 frames the chain differs by up to
    # 6.3e-3, and a step that rounds its actions to bfloat16 each step by as little as 6.1e-3.
    recipe = export_pi0.PI0ExportRecipe(recipe_config)
    list(recipe.parts())
    recipe.test_case()


def test_an_empty_camera_slot_is_left_out_with_the_same_actions_as_the_policy(recipe_config, monkeypatch):
    monkeypatch.setattr(export_pi05, "whole_policy_fits", lambda *args, **kwargs: True)
    plain, *_ = export_pi0.PI0ExportRecipe(recipe_config).parts()
    prefix = plain.module(*plain.example_inputs)[0].shape
    # The policy fills the slot with an image it leaves out of attention, after the cameras the frame holds.
    recipe_config.policy.empty_cameras = 1
    recipe_config.policy.validate_features()
    recipe = export_pi0.PI0ExportRecipe(recipe_config)
    embed, *_ = recipe.parts()
    assert embed.module(*embed.example_inputs)[0].shape == prefix
    recipe.test_case()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
def test_a_bfloat16_recipe_on_a_gpu_computes_as_the_policy(recipe_config, monkeypatch):
    """On a GPU, a bfloat16 pi0 runs its float32 vision tower under bfloat16 autocast. The recipe stores those
    linear weights in bfloat16, the same arithmetic, and its chain passes the bfloat16 check against the policy."""
    recipe_config.policy.dtype = torch.bfloat16
    recipe_config.policy.device = recipe_config.backend.device = "cuda"
    monkeypatch.setattr(export_pi05, "whole_policy_fits", lambda *args, float32=False: not float32)
    recipe = export_pi0.PI0ExportRecipe(recipe_config)
    list(recipe.parts())
    recipe.test_case()

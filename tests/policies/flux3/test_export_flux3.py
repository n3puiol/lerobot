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

"""The FLUX3 export recipe, on a tiny FLUX3 with a fake video autoencoder and text encoder."""

import numpy as np
import pytest
import torch

from lerobot.bundle.executorch import ExecuTorchProgram
from lerobot.export import BFLOAT16_TOLERANCE
from lerobot.export.backends.executorch_openvino import ExecuTorchOpenVINOConfig
from lerobot.export.backends.executorch_tensorrt import ExecuTorchTensorRTConfig
from lerobot.policies.flux3 import Flux3Policy
from tests.export.backends import needs_executorch_openvino
from tests.policies.flux3.export_stand_in import make_recipe
from tests.policies.flux3.helpers import single_config


@pytest.mark.parametrize("tensorrt", [True, False], ids=["tensorrt", "other_backend"])
def test_flux3_turns_off_weight_sharing_only_for_tensorrt(monkeypatch, tensorrt):
    """Only with TensorRT, since only `executorch_tensorrt` reads compile options."""
    recipe = make_recipe(monkeypatch)
    if tensorrt:
        recipe.cfg.backend = ExecuTorchTensorRTConfig()
    [part] = recipe.parts()
    assert part.compile_options == ({"deduplicate_weights": False} if tensorrt else {})


def test_a_float32_flux3_gets_the_bfloat16_tolerance(monkeypatch):
    """Its video encoder runs in bfloat16 whatever the policy's dtype."""
    assert make_recipe(monkeypatch).tolerance == BFLOAT16_TOLERANCE


class GripperFlip(torch.nn.Module):
    config = single_config(gripper_flip_dims=[-1])
    forward = Flux3Policy._flip


@needs_executorch_openvino
def test_openvino_flips_the_gripper_of_one_state(tmp_path):
    """OpenVINO 2026.5.1 does not compile `x[..., [-1]] = ...` when it writes a single value."""
    state, path = torch.randn(1, 6), tmp_path / "flip.pte"
    ExecuTorchOpenVINOConfig().compile(torch.export.export(GripperFlip(), (state,)), path)
    program = ExecuTorchProgram(path)
    (flipped,) = program(state.numpy())
    np.testing.assert_array_equal(program.to_numpy(flipped), GripperFlip()(state))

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

import pytest
import torch
from torch import nn

from lerobot.export.backends._single_frame_conv import lower_single_frame_convs
from lerobot.export.backends.executorch_xnnpack import ExecuTorchXNNPACKConfig
from tests.export.backends import needs_executorch

pytestmark = needs_executorch


class PaddedConv(nn.Module):
    def __init__(self, kernel_depth, sides, value=0):
        super().__init__()
        self.conv = nn.Conv3d(
            4, 8, (kernel_depth, 3, 3), stride=(1, 2, 1), padding=(0, 1, 0), dilation=(1, 1, 2), groups=2
        )
        self.sides = sides
        self.value = value

    def forward(self, x):
        if self.sides:
            x = nn.functional.pad(x, self.sides, value=self.value)
        return self.conv(x)


class UnregisteredPaddedConv(nn.Module):
    def __init__(self):
        super().__init__()
        # Not a submodule, so export lifts its weights as tensor constants.
        object.__setattr__(self, "inner", PaddedConv(3, (2, 2, 1, 1, 2, 0)))

    def forward(self, x):
        return self.inner(x)


@pytest.mark.parametrize(
    ("kernel_depth", "sides", "depth", "value", "rewrite"),
    [
        (3, (2, 2, 1, 1, 1, 0), 2, 0, True),
        (2, (), 3, 0, False),
        (3, (2, 2, 1, 1, 2, 0), 1, 1, False),
        (3, (2, 2, 1, 1, 2, 1), 1, 0, False),
        (1, (2, 2, 1, 1, 2, 0), 1, 0, False),
        (3, (1, 2, 1, 1, 2, 0), 1, 0, False),
        (3, (2, 2, 1, 2, 2, 0), 1, 0, False),
        (3, (-1, -1, 1, 1, 2, 0), 1, 0, False),
        (3, (2, 2, 1, 1, 2, 0, 0, 0, 1, 0), 1, 0, False),
    ],
)
def test_single_frame_convolution(kernel_depth, sides, depth, value, rewrite):
    model = PaddedConv(kernel_depth, sides, value)
    x = torch.randn(2, 4, depth, 12, 13)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert bool(program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)) != rewrite
    assert bool(program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv2d.default)) == rewrite
    torch.testing.assert_close(program.module()(x), model(x))


class PatchEmbedding(nn.Module):
    """A video vision tower's patch embedding under bfloat16 autocast: the kernel and its stride cover all of a
    patch's frames and pixels."""

    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(3, 8, (2, 4, 4), stride=(2, 4, 4))

    def forward(self, x):
        with torch.autocast("cpu", torch.bfloat16):
            return self.conv(x)


def test_patch_embedding_becomes_a_linear_layer():
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    model = PatchEmbedding()
    x = torch.randn(6, 3, 2, 4, 4)
    # As the trace step saves it and `lower` folds it: the weights a decomposed autocast region casts are constants.
    program = constant_prop_pass(torch.export.export(model, (x,)).run_decompositions({}))
    lower_single_frame_convs(program)
    graph = program.graph
    assert not graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)
    assert graph.find_nodes(op="call_function", target=torch.ops.aten.linear.default)
    torch.testing.assert_close(program.module()(x), model(x), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    ("kernel", "padding", "groups", "frame"),
    [
        ((1, 1), 0, 1, (12, 13)),
        ((3, 3), 0, 2, (3, 3)),
        ((2, 3), (0, 1, 1), 1, (2, 3)),
        ((2, 3), 0, 1, (2, 3)),
    ],
)
def test_only_a_kernel_that_covers_the_whole_frame_becomes_a_linear_layer(kernel, padding, groups, frame):
    model = nn.Conv3d(4, 8, (1, *kernel), padding=padding, groups=groups)
    x = torch.randn(2, 4, 1, *frame)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    linear = (kernel, padding, groups) == ((2, 3), 0, 1)
    assert not program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)
    assert bool(program.graph.find_nodes(op="call_function", target=torch.ops.aten.linear.default)) == linear
    torch.testing.assert_close(program.module()(x), model(x))


def test_channels_last_frames_still_become_channels():
    model = PaddedConv(2, ())
    # The frames of a channel are not next to each other in memory, so they cannot be viewed as channels.
    x = torch.randn(2, 4, 2, 12, 13).to(memory_format=torch.channels_last_3d)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv2d.default)
    torch.testing.assert_close(program.module()(x), model(x))


def test_an_unbatched_frame_keeps_the_conv3d():
    model = PaddedConv(3, (2, 2, 1, 1, 2, 0))
    x = torch.randn(4, 1, 1, 13)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)
    torch.testing.assert_close(program.module()(x), model(x))


def test_a_replicate_pad_keeps_the_conv3d():
    class ReplicatePaddedConv(PaddedConv):
        def forward(self, x):
            return self.conv(nn.functional.pad(x, self.sides, mode="replicate"))

    model = ReplicatePaddedConv(3, (2, 2, 1, 1, 2, 0))
    x = torch.randn(1, 4, 1, 8, 8)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)
    torch.testing.assert_close(program.module()(x), model(x))


def test_a_convolution_that_pads_time_itself_keeps_its_frames():
    # With a long time stride, a convolution that pads time also makes one frame, but its taps start on the padding.
    model = PaddedConv(2, ())
    model.conv.padding, model.conv.stride = (1, 0, 0), (3, 2, 1)
    x = torch.randn(1, 4, 2, 8, 8)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)
    torch.testing.assert_close(program.module()(x), model(x))


def test_a_channels_last_frame_keeps_the_contiguous_output_a_view_reads():
    class Viewed(PaddedConv):
        def forward(self, x):
            return super().forward(x).view(-1)

    model = Viewed(3, (2, 2, 1, 1, 2, 0))
    # Channels last once the frame axis is dropped, a layout the 2D convolution would follow.
    x = torch.randn(2 * 4 * 12 * 13).as_strided((2, 4, 1, 12, 13), (624, 1, 4, 52, 4))
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv2d.default)
    torch.testing.assert_close(program.module()(x), model(x))


def test_preserves_nonfinite_temporal_coefficient():
    model = PaddedConv(3, (0, 0, 0, 0, 2, 0))
    with torch.no_grad():
        model.conv.weight[0, 0, 0, 0, 0] = torch.inf
    x = torch.randn(1, 4, 1, 8, 8)
    program = torch.export.export(model, (x,))
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)
    torch.testing.assert_close(program.module()(x), model(x), equal_nan=True)


def test_input_supplied_kernel():
    class DynamicWeights(nn.Module):
        def forward(self, x, w):
            return nn.functional.conv3d(x, w)

    inputs = (torch.rand(1, 1, 1, 4, 4), torch.rand(1, 1, 1, 1, 1))
    program = torch.export.export(DynamicWeights(), inputs)
    lower_single_frame_convs(program)
    assert program.graph.find_nodes(op="call_function", target=torch.ops.aten.conv3d.default)


def test_xnnpack_delegates_the_convolution(tmp_path, caplog):
    from executorch.exir._serialize._program import deserialize_pte_binary

    path = tmp_path / "single-frame.pte"
    x = torch.rand(2, 4, 1, 12, 13)
    ExecuTorchXNNPACKConfig().compile(torch.export.export(UnregisteredPaddedConv(), (x,)), path)
    assert "neither contiguous nor channels-last" not in caplog.text
    plan = deserialize_pte_binary(path.read_bytes()).program.execution_plan[0]
    assert [delegate.id for delegate in plan.delegates] == ["XnnpackBackend"]
    assert not plan.operators


def test_xnnpack_runs_a_bfloat16_patch_embedding(tmp_path):
    from executorch.exir._serialize._program import deserialize_pte_binary

    path = tmp_path / "patch-embedding.pte"
    model = PatchEmbedding()
    program = torch.export.export(model, (torch.rand(6, 3, 2, 4, 4),)).run_decompositions({})
    ExecuTorchXNNPACKConfig().compile(program, path)
    plan = deserialize_pte_binary(path.read_bytes()).program.execution_plan[0]
    assert "XnnpackBackend" in [delegate.id for delegate in plan.delegates]
    operators = {operator.name for operator in plan.operators}
    assert not operators & {"aten::convolution", "aten::linear", "aten::addmm", "aten::mm"}

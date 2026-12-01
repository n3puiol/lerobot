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


@pytest.mark.parametrize(
    ("kernel_depth", "sides", "depth", "value", "rewrite"),
    [
        (3, (2, 2, 1, 1, 2, 0), 1, 0, True),
        (1, (), 1, 0, True),
        (3, (2, 2, 1, 1, 2, 0), 4, 0, False),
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
    model = PaddedConv(3, (2, 2, 1, 1, 2, 0))
    model.conv.padding = (1, 1, 0)
    x = torch.randn(1, 4, 1, 8, 8)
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

    model = PaddedConv(3, (2, 2, 1, 1, 2, 0))
    x = torch.rand(2, 4, 1, 12, 13)
    path = tmp_path / "single-frame.pte"
    ExecuTorchXNNPACKConfig().compile(torch.export.export(model, (x,)), path)
    assert "neither contiguous nor channels-last" not in caplog.text
    plan = deserialize_pte_binary(path.read_bytes()).program.execution_plan[0]
    assert [delegate.id for delegate in plan.delegates] == ["XnnpackBackend"]
    assert not plan.operators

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

"""Lower single-frame ATen convolutions to the 2D convolution XNNPACK can delegate."""

from collections.abc import Sequence

import torch
from torch.export import ExportedProgram
from torch.fx import Node, map_arg

aten = torch.ops.aten


def _triple(values: Sequence[int]) -> tuple[int, ...]:
    return tuple(values) * 3 if len(values) == 1 else tuple(values)


def _zero_padding(node: Node) -> tuple[Node, tuple[int, ...]] | None:
    if node.target != aten.pad.default:
        return node, (0,) * 6

    # ATen orders pad pairs from the innermost dimension outwards.
    tensor, sides, *options = node.args
    if options and options.pop(0) != "constant":
        return None
    if options and options[0] not in (None, 0):
        return None
    if len(sides) > 6 or any(side < 0 for side in sides):
        return None
    return tensor, tuple(sides) + (0,) * (6 - len(sides))


def _as_conv2d(
    program: ExportedProgram,
    node: Node,
    input: Node,
    weight: Node,
    bias: Node | None = None,
    stride: Sequence[int] = (1,),
    padding: Sequence[int] = (0,),
    dilation: Sequence[int] = (1,),
    groups: int = 1,
) -> Node | None:
    stride, padding, dilation = _triple(stride), _triple(padding), _triple(dilation)
    if padding[0]:
        return None
    padded = _zero_padding(input)
    if padded is None:
        return None
    frame, (left, right, top, bottom, front, back) = padded
    shape = frame.meta["val"].shape
    if len(shape) != 5 or shape[2] != 1 or left != right or top != bottom or back:
        return None

    name = program.graph_signature.inputs_to_parameters.get(weight.name)
    if name is None:
        return None
    kernel = program.state_dict[name]
    if kernel.shape[2] != front + 1:
        return None
    # Zero times an infinite or NaN coefficient still contributes NaN to the original convolution.
    if front and not torch.isfinite(kernel[:, :, :front]).all().item():
        return None

    def emit(op: torch._ops.OpOverload, *args, **kwargs) -> Node:
        new = node.graph.call_function(op, args, kwargs)
        new.meta = {**node.meta, "val": op(*map_arg(args, lambda n: n.meta["val"]), **kwargs)}
        new.meta.pop("tensor_meta", None)
        return new

    with node.graph.inserting_before(node):
        # A view keeps the size-1 frame axis change inside XNNPACK, where a squeeze would run as a copy.
        image = emit(aten.view.default, frame, [*shape[:2], *shape[3:]])
        # A causal kernel sees only its final weight slice at the single real frame.
        last_slice = emit(aten.select.int, weight, 2, front)
        # Folded as is, the slice would be a strided constant, which ExecuTorch warns about.
        last_slice = emit(aten.clone.default, last_slice, memory_format=torch.contiguous_format)
        spatial_pad = [padding[1] + top, padding[2] + left]
        output = emit(
            aten.conv2d.default, image, last_slice, bias, stride[1:], spatial_pad, dilation[1:], groups
        )
        image_shape = output.meta["val"].shape
        output = emit(aten.view.default, output, [*image_shape[:2], 1, *image_shape[2:]])
        # The 2D convolution follows the unpadded frame's layout, which may be channels last, and later views
        # of the output rely on the contiguous layout of the original.
        if not output.meta["val"].is_contiguous():
            output = emit(aten.clone.default, output, memory_format=torch.contiguous_format)
        return output


def lower_single_frame_convs(program: ExportedProgram) -> None:
    """Replace one-frame convolutions whose temporal kernel sees only leading zeros and the frame."""
    graph = program.graph
    changed = False
    for node in graph.find_nodes(op="call_function", target=aten.conv3d.default):
        replacement = _as_conv2d(program, node, *node.args, **node.kwargs)
        if replacement is not None:
            node.replace_all_uses_with(replacement)
            program.graph_signature.replace_all_uses(node.name, replacement.name)
            graph.erase_node(node)
            changed = True
    if changed:
        program.graph_module.recompile()
        program.validate()

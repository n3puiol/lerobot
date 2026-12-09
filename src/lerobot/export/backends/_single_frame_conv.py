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

"""Lower ATen 3D convolutions that make a single frame to a 2D convolution or a linear layer, for XNNPACK."""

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


def _kernel(program: ExportedProgram, weight: Node) -> torch.Tensor | None:
    """The values of `weight` when it is a parameter or a lifted tensor constant of the program.

    `lower` folds the constants first, so a kernel that a decomposed autocast region casts is a lifted tensor
    constant, as are the weights of a module that is not a submodule, such as FastWAM's video autoencoder.
    """
    signature = program.graph_signature
    if weight.name in signature.inputs_to_parameters:
        return program.state_dict[signature.inputs_to_parameters[weight.name]]
    if weight.name in signature.inputs_to_lifted_tensor_constants:
        return program.constants[signature.inputs_to_lifted_tensor_constants[weight.name]]
    return None


def _lower(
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
    frames, (left, right, top, bottom, front, back) = padded
    shape = frames.meta["val"].shape
    if len(shape) != 5 or left != right or top != bottom or back:
        return None

    kernel = _kernel(program, weight)
    if kernel is None:
        return None
    depth = shape[2]
    if kernel.shape[2] != front + depth:
        return None
    # Zero times an infinite or NaN coefficient still contributes NaN to the original convolution.
    if front and not torch.isfinite(kernel[:, :, :front]).all().item():
        return None

    def emit(op: torch._ops.OpOverload, *args, **kwargs) -> Node:
        new = node.graph.call_function(op, args, kwargs)
        new.meta = {**node.meta, "val": op(*map_arg(args, lambda n: n.meta["val"]), **kwargs)}
        new.meta.pop("tensor_meta", None)
        return new

    out_channels, group_channels, _, height, width = kernel.shape
    spatial_pad = [padding[1] + top, padding[2] + left]
    # XNNPACK has no bfloat16 convolution, but it has a bfloat16 linear layer, which a one-pixel convolution is.
    one_pixel = groups == 1 and not any(spatial_pad) and (height, width) == tuple(shape[3:])
    with node.graph.inserting_before(node):
        # Past the zeros a causal pad puts in front, the kernel's time taps meet the frames one to one.
        taps = emit(aten.slice.Tensor, weight, 2, front, front + depth)
        # The views below need a contiguous kernel, and a strided folded constant would make ExecuTorch warn.
        taps = emit(aten.clone.default, taps, memory_format=torch.contiguous_format)
        # Each channel's frames become consecutive values. On a contiguous input this is a view, which keeps
        # the frame axis change inside XNNPACK, where a copy would not.
        if one_pixel:
            pixels = emit(aten.reshape.default, frames, [shape[0], -1])
            taps = emit(aten.view.default, taps, [out_channels, -1])
            output = emit(aten.linear.default, pixels, taps, bias)
        else:
            # Each group keeps its own channels, since a channel's frames stay next to each other.
            image = emit(aten.reshape.default, frames, [shape[0], shape[1] * depth, *shape[3:]])
            taps = emit(aten.view.default, taps, [out_channels, group_channels * depth, height, width])
            output = emit(
                aten.conv2d.default, image, taps, bias, stride[1:], spatial_pad, dilation[1:], groups
            )
        output = emit(aten.view.default, output, list(node.meta["val"].shape))
        # The 2D convolution follows the unpadded frames' layout, which may be channels last, and later views
        # of the output rely on the contiguous layout of the original.
        if not output.meta["val"].is_contiguous():
            output = emit(aten.clone.default, output, memory_format=torch.contiguous_format)
        return output


def lower_single_frame_convs(program: ExportedProgram) -> None:
    """Replace convolutions whose time taps each meet one input frame or one zero a causal pad puts in front.

    The output then has a single frame: on one input frame, the causal convolution of a video encoder; on as many
    frames as the kernel has taps, the patch embedding of a video vision tower.
    """
    graph = program.graph
    changed = False
    for node in graph.find_nodes(op="call_function", target=aten.conv3d.default):
        replacement = _lower(program, node, *node.args, **node.kwargs)
        if replacement is not None:
            node.replace_all_uses_with(replacement)
            program.graph_signature.replace_all_uses(node.name, replacement.name)
            graph.erase_node(node)
            changed = True
    if changed:
        program.graph_module.recompile()
        program.validate()

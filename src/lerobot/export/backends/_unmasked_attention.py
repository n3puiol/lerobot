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

"""Decompose SDPA that hides no key into matrix products and a softmax, without a guard for hidden rows."""

import torch
from torch import Tensor
from torch.export import ExportedProgram
from torch.fx import GraphModule, Node

_SDPA = torch.ops.aten.scaled_dot_product_attention.default


def _attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attn_mask: Tensor | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> Tensor:
    q, k, v = (x.flatten(0, 1).float() for x in (query, key, value))
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    weights = torch.bmm(q * scale, k.transpose(1, 2)).softmax(-1)
    result = torch.bmm(weights, v).reshape(query.shape).to(query.dtype)
    # SDPA's own layout for inputs transposed from (batch, seq, heads, dim), which callers view that way.
    return result.transpose(1, 2).contiguous().transpose(1, 2)


def _can_decompose(
    program: ExportedProgram,
    query: Node,
    key: Node,
    value: Node,
    attn_mask: Node | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> bool:
    if is_causal or dropout_p:
        return False
    q, k, v = (node.meta["val"] for node in (query, key, value))
    if q.ndim != 4 or not (q.shape == k.shape == v.shape):
        return False
    if attn_mask is None:
        return True
    # Folding turns a mask built from constants into a lifted constant; a mask from an input may hide keys.
    name = program.graph_signature.inputs_to_lifted_tensor_constants.get(attn_mask.name)
    if name is None:
        return False
    mask = program.constants[name]
    return bool((mask if mask.dtype == torch.bool else mask == 0).all())


def decompose_unmasked_attention(program: ExportedProgram) -> ExportedProgram:
    """Decompose SDPA when every call in `program` has the supported shape, layout and mask."""
    nodes = program.graph.find_nodes(op="call_function", target=_SDPA)
    # A decomposition table also applies inside higher-order operators, whose branch inputs may differ.
    if not nodes or any(isinstance(child, GraphModule) for child in program.graph_module.children()):
        return program
    if all(
        _can_decompose(program, *n.args, **n.kwargs) and n.meta["val"].transpose(1, 2).is_contiguous()
        for n in nodes
    ):
        return program.run_decompositions({_SDPA: _attention})
    return program

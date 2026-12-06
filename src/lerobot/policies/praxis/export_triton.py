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

"""What the Triton kernels that Praxis-1's export gives TensorRT as plugins share.

Importing this module registers no operator: each kernel's own module does, so a compile step that names one of
them registers only its operators.
"""

from __future__ import annotations

import functools
from typing import Any

# The most experts a grouped GEMM kernel finds a row tile's expert among, a power of two.
MAX_EXPERTS = 128
# The grouped GEMM kernels read 16 values at a time along K and write their output columns 16 at a time, so both
# sizes are multiples of it.
ALIGNMENT = 16


def _triton_op():
    try:
        import torch_tensorrt
    except ImportError:
        return None
    return getattr(getattr(torch_tensorrt, "kernels", None), "triton_op", None)


def _compiled_kernel_plugin() -> bool:
    """Whether TensorRT has Torch-TensorRT's CompiledKernel plugin, which launches a Triton kernel that needs more than
    the 48 KiB of shared memory TensorRT's AOT plugin launch gives it. Torch-TensorRT's runtime library registers it
    (pytorch/TensorRT#5134)."""
    try:
        import tensorrt
    except ImportError:
        return False
    return tensorrt.get_plugin_registry().get_creator("CompiledKernel", "1", "torch_tensorrt") is not None


@functools.cache
def _row_tile() -> Any:
    """The Triton function `row_tile` of the grouped GEMM kernels, made on first use, since Triton is imported only
    where a plugin is built."""
    import triton
    import triton.language as tl

    @triton.jit
    def row_tile(
        pid,
        tiles_n,
        offsets,
        M,
        EXPERTS,
        MAX_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        ROWS_FASTEST: tl.constexpr,
    ):
        # The expert, rows and column tile of program `pid`. Rows past the last offset belong to no expert (`expert`
        # -1). By default N tiles vary fastest, so the row tiles of one expert run together and share its weights
        # through L2. With ROWS_FASTEST the row tiles of an expert vary fastest, so the programs that run together
        # read the same weight columns, each from memory once: where memory bandwidth limits a kernel, as on Thor,
        # that is faster.
        tile = pid // tiles_n
        experts = tl.arange(0, MAX_EXPERTS)
        valid = experts < EXPERTS
        starts = tl.load(offsets + experts - 1, mask=valid & (experts > 0), other=0)
        ends = tl.where(valid, tl.load(offsets + experts, mask=valid, other=0), starts)
        expert_tiles = (ends - starts + BLOCK_M - 1) // BLOCK_M
        tiles_through = tl.cumsum(expert_tiles, axis=0)
        total_tiles = tl.sum(expert_tiles, axis=0)
        expert = tl.sum((tiles_through <= tile).to(tl.int32), axis=0)
        selected = experts == expert
        first_tile = tl.sum(tl.where(selected, tiles_through - expert_tiles, 0), axis=0)
        expert_tile = tile - first_tile
        tile_n = pid % tiles_n
        if ROWS_FASTEST:
            local = pid - first_tile * tiles_n
            # At least 1, except past the last offset, where the rows are set below.
            count = tl.maximum(tl.sum(tl.where(selected, expert_tiles, 0), axis=0), 1)
            expert_tile = local % count
            tile_n = local // count
        first_row = tl.sum(tl.where(selected, starts, 0), axis=0) + expert_tile * BLOCK_M
        end = tl.minimum(tl.sum(tl.where(selected, ends, 0), axis=0), M)
        if tile >= total_tiles:
            first_row = tl.load(offsets + EXPERTS - 1) + (tile - total_tiles) * BLOCK_M
            end = M
            expert = -1
            tile_n = pid % tiles_n
        r = first_row + tl.arange(0, BLOCK_M)
        return expert, r, (r >= 0) & (r < end), tile_n

    return row_tile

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

"""The first half of Praxis-1's float8 experts as one TensorRT plugin, for its export.

With `--quantize=fp8` each mixture-of-experts layer rounds the input row of every (token, expert) pair to float8 in
expert order, multiplies it by its expert's float8 gate and up columns, and applies SwiGLU to the bfloat16 products
(`praxis_core.layers._float8_experts`). As three operations, TensorRT writes the float8 rows and both products to
memory and reads them back. A row's float8 scale depends only on its token, so the tokens are rounded once
(`export_float8_rows`), and the plugin is one Triton kernel that reads each token's float8 row and scale through the
index, multiplies it by the gate and the up columns of its expert on `tcgen05` or `wgmma` float8 tensor cores, applies
both scales, and writes only `silu(gate) * up`. It rounds as the operator's PyTorch side does: both scaled products to
bfloat16, then the SiLU, then the product. Its results differ from that side only in the order of the products'
float32 sums, in where the scales apply (that side scales the float8 values before it multiplies them on GPUs where
PyTorch has no float8 grouped GEMM), and in the last bit of the SiLU's exponential.

`tcgen05` (sm_100 and sm_110) keeps both products in tensor memory. `wgmma` (sm_90) keeps them in registers, and the
tile that keeps its tensor cores busy needs 144 KiB of shared memory when Triton may assume aligned pointers, as with
the alignment hint of pytorch/TensorRT#4875 (32 KiB without it, unpipelined). Only Torch-TensorRT's CompiledKernel
plugin launches more than 48 KiB (pytorch/TensorRT#5134), so sm_90 registers the plugin only where TensorRT has
it. On other GPUs, and when the plugin does not build, the separate operations run instead.

Importing this module registers the operator `lerobot_praxis::float8_gate_up` if the GPU has `tcgen05` or `wgmma` and
the installed Torch-TensorRT makes TensorRT plugins of Triton kernels and builds this one.
`FLOAT8_GATE_UP` is then a `praxis_core.layers.Float8GateUp` that calls it, and None otherwise. A part that traces it
names this module in its `operator_modules`.
"""

from __future__ import annotations

import logging

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor

from .export_triton import ALIGNMENT, MAX_EXPERTS, _compiled_kernel_plugin, _row_tile, _triton_op
from .praxis_core import layers as praxis_layers

logger = logging.getLogger(__name__)

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages). Each program computes the same columns of gate and of up, in
# two accumulators. Float8 tensor cores take 32 values of K per step. With tcgen05 the accumulators are in tensor
# memory, and 2 pipeline stages of 64 deep tiles fit the 48 KiB of shared memory TensorRT's AOT plugin launch gives a
# kernel (40 KiB; 3 would need 60 KiB).
TCGEN05_CONFIG = (64, 128, 64, 4, 2)
# wgmma (sm_90) keeps the accumulators in registers; 3 stages of 128 x 128 x 128 tiles need 144 KiB, which only
# Torch-TensorRT's CompiledKernel plugin launches.
WGMMA_CONFIG = (128, 128, 128, 8, 3)


# The operator takes the bank's scales as (EXPERTS, 2, H): Torch-TensorRT derives the plugin's output shape from its
# inputs' dimensions only by sums and products, and TensorRT takes a float8 constant, the bank, only as it is stored.
def _float8_gate_up_meta(
    tokens: Tensor, tokens_scale: Tensor, index: Tensor, bank: Tensor, bank_scale: Tensor, offsets: Tensor
) -> Tensor:
    return tokens.new_empty(index.shape[0], bank_scale.shape[2], dtype=torch.bfloat16)


def _float8_gate_up_eager(
    tokens: Tensor, tokens_scale: Tensor, index: Tensor, bank: Tensor, bank_scale: Tensor, offsets: Tensor
) -> Tensor:
    gate_up = praxis_layers._float8_grouped_mm_pytorch(
        tokens[index], tokens_scale[index], bank, bank_scale.flatten(1), offsets, torch.bfloat16
    )
    gate, up = gate_up.chunk(2, dim=-1)
    return F.silu(gate) * up


def _config() -> tuple[int, int, int, int, int] | None:
    capability = torch.cuda.get_device_capability()
    if capability == (9, 0):
        return WGMMA_CONFIG if _compiled_kernel_plugin() else None
    return TCGEN05_CONFIG if (10, 0) <= capability < (12, 0) else None


def _register() -> praxis_layers.Float8GateUp | None:
    triton_op = _triton_op()
    if triton_op is None or not torch.cuda.is_available() or (config := _config()) is None:
        return None
    block_m, block_n, block_k, num_warps, num_stages = config
    import triton
    import triton.language as tl

    row_tile = _row_tile()

    @triton.jit
    def float8_gate_up_kernel(
        tokens,
        tokens_scale,
        index,
        bank,
        bank_scale,
        offsets,
        m,
        h,
        k,
        num_experts,
        hidden,
        MAX_EXPERTS: tl.constexpr,  # noqa: N803
        BLOCK_M: tl.constexpr,  # noqa: N803
        BLOCK_N: tl.constexpr,  # noqa: N803
        BLOCK_K: tl.constexpr,  # noqa: N803
    ):
        # h and k are multiples of 16 (`float8_gate_up` checks). Written so, the compiler knows it, and pipelines and
        # widens the loads as it does for constant sizes.
        h = (h // 16) * 16
        k = (k // 16) * 16
        expert, r, row_mask, tile_n = row_tile(
            tl.program_id(0), tl.cdiv(h, BLOCK_N), offsets, m, num_experts, MAX_EXPERTS, BLOCK_M, True
        )
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < h
        if expert < 0:
            tl.store(
                hidden + r.to(tl.int64)[:, None] * h + cols[None, :],
                tl.zeros((BLOCK_M, BLOCK_N), dtype=hidden.dtype.element_ty),
                mask=row_mask[:, None] & col_mask[None, :],
            )
            return
        token = tl.load(index + r, mask=row_mask, other=0)
        ks = tl.arange(0, BLOCK_K)
        a = tokens + token[:, None] * k + ks[None, :]
        # The bank holds each expert's gate columns, then its up columns, each column's k values together:
        # (experts, 2 * h, k).
        b = bank + expert.to(tl.int64) * 2 * h * k + cols.to(tl.int64)[None, :] * k + ks[:, None]
        acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for step in range(0, tl.cdiv(k, BLOCK_K)):
            k_mask = ks < k - step * BLOCK_K
            a_tile = tl.load(a, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            b_mask = k_mask[:, None] & col_mask[None, :]
            acc_gate = tl.dot(a_tile, tl.load(b, mask=b_mask, other=0.0), acc_gate)
            acc_up = tl.dot(a_tile, tl.load(b + h * k, mask=b_mask, other=0.0), acc_up)
            a += BLOCK_K
            b += BLOCK_K
        a_scale = tl.load(tokens_scale + token, mask=row_mask, other=0.0)
        scales = bank_scale + expert.to(tl.int64) * 2 * h + cols
        gate_scale = tl.load(scales, mask=col_mask, other=0.0)
        up_scale = tl.load(scales + h, mask=col_mask, other=0.0)
        gate = (acc_gate * a_scale[:, None] * gate_scale[None, :]).to(tl.bfloat16).to(tl.float32)
        up = (acc_up * a_scale[:, None] * up_scale[None, :]).to(tl.bfloat16).to(tl.float32)
        silu = tl.math.div_rn(gate, 1.0 + tl.exp(-gate)).to(tl.bfloat16).to(tl.float32)
        tl.store(
            hidden + r.to(tl.int64)[:, None] * h + cols[None, :],
            (silu * up).to(hidden.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )

    signature = {
        "tokens": "*fp8e4nv",
        "tokens_scale": "*fp32",
        "index": "*i64",
        "bank": "*fp8e4nv",
        "bank_scale": "*fp32",
        "offsets": "*i32",
        "m": "i32",
        "h": "i32",
        "k": "i32",
        "num_experts": "i32",
        "hidden": "*bf16",
    }

    def float8_gate_up(
        tokens: Tensor, tokens_scale: Tensor, index: Tensor, bank: Tensor, bank_scale: Tensor, offsets: Tensor
    ) -> Tensor:
        experts, n, k = bank.shape
        if tokens.shape[1] != k or n % (2 * ALIGNMENT) or k % ALIGNMENT or experts > MAX_EXPERTS:
            raise ValueError(
                f"The float8 gate and up plugin takes rows of K values and at most {MAX_EXPERTS} experts of 2H x K "
                f"weights, K and H multiples of {ALIGNMENT}, not rows of {tokens.shape[1]} values and {experts} "
                f"experts of {n} x {k}."
            )
        return torch.ops.lerobot_praxis.float8_gate_up(
            tokens, tokens_scale, index, bank, bank_scale.unflatten(1, (2, n // 2)), offsets
        )

    try:
        triton_op(
            "lerobot_praxis::float8_gate_up",
            float8_gate_up_kernel,
            signature,
            {"MAX_EXPERTS": MAX_EXPERTS, "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k},
            # Each expert and the rows past the last offset can end in a partial row tile.
            grid=lambda inputs, outputs: (
                ((inputs[2].shape_expr[0] + block_m - 1) // block_m + inputs[3].shape_expr[0])
                * ((inputs[4].shape_expr[2] + block_n - 1) // block_n),
            ),
            meta_fn=_float8_gate_up_meta,
            extra_args_fn=lambda inputs, outputs: [
                inputs[2].shape_expr[0],
                inputs[4].shape_expr[2],
                inputs[3].shape_expr[2],
                inputs[3].shape_expr[0],
            ],
            eager_fn=_float8_gate_up_eager,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    except (ValueError, RuntimeError) as error:
        # Such as more shared memory than this Torch-TensorRT launches a plugin kernel with, or a launch feature the
        # plugin path cannot reproduce on this GPU.
        logger.warning(
            "Torch-TensorRT does not build the float8 gate and up plugin, so the experts gather their rows and run "
            "the grouped GEMM and SwiGLU apart: %s",
            error,
        )
        return None
    return float8_gate_up


FLOAT8_GATE_UP = _register()

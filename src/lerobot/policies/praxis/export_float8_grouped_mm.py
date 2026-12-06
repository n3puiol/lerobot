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

"""The grouped GEMMs of Praxis-1's float8 experts as one TensorRT plugin, for its export.

With `--quantize=fp8` each routed expert multiplies float8 rows, with a float32 scale per row, by its float8
weights, with a float32 scale per output column (`praxis_core.layers._float8_grouped_mm`). PyTorch's
`torch._scaled_grouped_mm` runs only on sm_90 and sm_100, and TensorRT has no layer for it on other GPUs. The
plugin is one Triton kernel that multiplies each row by its own expert's weights on float8 tensor cores
(`mma.sync` on sm_89, sm_120 and sm_121, `wgmma` on sm_90, and `tcgen05` on sm_100 and sm_110 where
Torch-TensorRT lets a plugin kernel use tensor memory) and applies both scales to the float32 sums. Its
results differ from the operator's PyTorch side (`_float8_grouped_mm_pytorch`) only in the order of those sums.

Importing this module registers the operator `lerobot_praxis::float8_grouped_mm` if CUDA is available and the
installed Torch-TensorRT makes TensorRT plugins of Triton kernels and builds this one for the GPU.
`FLOAT8_GROUPED_MM` is then a `praxis_core.layers.Float8GroupedMM` that calls it, and None otherwise. A part that
traces it names this module in its `operator_modules`.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from .export_triton import ALIGNMENT, MAX_EXPERTS, _compiled_kernel_plugin, _row_tile, _triton_op
from .praxis_core import layers as praxis_layers

logger = logging.getLogger(__name__)

# (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages), fastest first. Float8 tensor cores take 32 values of K per step,
# so a 64 deep tile keeps them busy. TensorRT's AOT plugin launch gives a kernel 48 KiB of shared memory: 3 stages of
# the mma.sync and wgmma tiles below (32 and 48 KiB), 2 of the tcgen05 ones (40 KiB). The wgmma tile's 3 stages fill
# the 48 KiB to the byte, so 2 stages come after them. These sizes assume that Torch-TensorRT gives the kernel Triton's
# pointer alignment hint. Without it Triton pipelines no loads, and every config fits.
CONFIGS = ((128, 128, 64, 4, 3), (128, 128, 64, 4, 2))
# wgmma (sm_90): 144 KiB, 26% faster on an H100 at Praxis-1's shapes than 128 x 128 x 64. Only Torch-TensorRT's
# CompiledKernel plugin launches a kernel that needs more than 48 KiB, so sm_90 tries it only where TensorRT has that
# plugin (pytorch/TensorRT#5134).
WGMMA_CONFIGS = ((128, 256, 128, 8, 3), *CONFIGS)
# tcgen05 (sm_100, sm_110): the fastest config within 48 KiB on Jetson Thor at Praxis-1's shapes, 4% faster than
# 128 x 128 x 64, which there fits only 2 stages too.
TCGEN05_CONFIGS = ((64, 256, 64, 4, 2),)


def _float8_grouped_mm_meta(
    rows: Tensor, rows_scale: Tensor, bank: Tensor, bank_scale: Tensor, offsets: Tensor
) -> Tensor:
    return rows.new_empty(rows.shape[0], bank.shape[1], dtype=torch.bfloat16)


def _float8_grouped_mm_eager(
    rows: Tensor, rows_scale: Tensor, bank: Tensor, bank_scale: Tensor, offsets: Tensor
) -> Tensor:
    return praxis_layers._float8_grouped_mm_pytorch(
        rows, rows_scale, bank, bank_scale, offsets, torch.bfloat16
    )


def _configs() -> tuple[tuple[int, int, int, int, int], ...]:
    capability = torch.cuda.get_device_capability()
    if capability == (9, 0):
        return WGMMA_CONFIGS if _compiled_kernel_plugin() else CONFIGS
    if (10, 0) <= capability < (12, 0):
        return TCGEN05_CONFIGS
    # Float8 tensor cores start at sm_89: below it, Triton refuses the kernel's float8 type.
    return CONFIGS if capability >= (8, 9) else ()


def _register() -> praxis_layers.Float8GroupedMM | None:
    triton_op = _triton_op()
    if triton_op is None or not torch.cuda.is_available() or not (configs := _configs()):
        return None
    import triton
    import triton.language as tl

    row_tile = _row_tile()

    @triton.jit
    def float8_grouped_mm_kernel(
        rows,
        rows_scale,
        bank,
        bank_scale,
        offsets,
        M,
        N,
        K,
        EXPERTS,
        out,
        MAX_EXPERTS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # N and K are multiples of 16 (`float8_grouped_mm` checks). Written so, the compiler knows it, and
        # pipelines and widens the loads as it does for constant sizes.
        N = (N // 16) * 16
        K = (K // 16) * 16
        expert, r, row_mask, tile_n = row_tile(
            tl.program_id(0), tl.cdiv(N, BLOCK_N), offsets, M, EXPERTS, MAX_EXPERTS, BLOCK_M, False
        )
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        col_mask = cols < N
        if expert < 0:
            tl.store(
                out + r.to(tl.int64)[:, None] * N + cols[None, :],
                tl.zeros((BLOCK_M, BLOCK_N), dtype=out.dtype.element_ty),
                mask=row_mask[:, None] & col_mask[None, :],
            )
            return
        ks = tl.arange(0, BLOCK_K)
        a = rows + r.to(tl.int64)[:, None] * K + ks[None, :]
        b = bank + expert.to(tl.int64) * K * N + cols.to(tl.int64)[None, :] * K + ks[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            k_mask = ks < K - k * BLOCK_K
            a_tile = tl.load(a, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            b_tile = tl.load(b, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
            acc = tl.dot(a_tile, b_tile, acc)
            a += BLOCK_K
            b += BLOCK_K
        a_scale = tl.load(rows_scale + r, mask=row_mask, other=0.0)
        b_scale = tl.load(bank_scale + expert.to(tl.int64) * N + cols, mask=col_mask, other=0.0)
        acc = acc * a_scale[:, None] * b_scale[None, :]
        tl.store(
            out + r.to(tl.int64)[:, None] * N + cols[None, :],
            acc.to(out.dtype.element_ty),
            mask=row_mask[:, None] & col_mask[None, :],
        )

    signature = {
        "rows": "*fp8e4nv",
        "rows_scale": "*fp32",
        "bank": "*fp8e4nv",
        "bank_scale": "*fp32",
        "offsets": "*i32",
        "M": "i32",
        "N": "i32",
        "K": "i32",
        "EXPERTS": "i32",
        "out": "*bf16",
    }

    def float8_grouped_mm(
        rows: Tensor, rows_scale: Tensor, bank: Tensor, bank_scale: Tensor, offsets: Tensor
    ) -> Tensor:
        experts, n, k = bank.shape
        if n % ALIGNMENT or k % ALIGNMENT or experts > MAX_EXPERTS:
            raise ValueError(
                f"The float8 grouped GEMM plugin takes at most {MAX_EXPERTS} experts whose weights' sizes are "
                f"multiples of {ALIGNMENT}, not {experts} experts of {k} x {n}."
            )
        return torch.ops.lerobot_praxis.float8_grouped_mm(rows, rows_scale, bank, bank_scale, offsets)

    for block_m, block_n, block_k, num_warps, num_stages in configs:
        try:
            triton_op(
                "lerobot_praxis::float8_grouped_mm",
                float8_grouped_mm_kernel,
                signature,
                {"MAX_EXPERTS": MAX_EXPERTS, "BLOCK_M": block_m, "BLOCK_N": block_n, "BLOCK_K": block_k},
                # Each expert and the rows past the last offset can end in a partial row tile.
                grid=lambda inputs, outputs, block_m=block_m, block_n=block_n: (
                    ((inputs[0].shape_expr[0] + block_m - 1) // block_m + inputs[2].shape_expr[0])
                    * ((inputs[2].shape_expr[1] + block_n - 1) // block_n),
                ),
                meta_fn=_float8_grouped_mm_meta,
                extra_args_fn=lambda inputs, outputs: [
                    inputs[0].shape_expr[0],
                    inputs[2].shape_expr[1],
                    inputs[2].shape_expr[2],
                    inputs[2].shape_expr[0],
                ],
                eager_fn=_float8_grouped_mm_eager,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        except ValueError as error:
            # More shared memory than the launch allows the kernel on this GPU. Torch-TensorRT checks that before it
            # registers anything, so the next config can still register the operator.
            failure: Exception = error
        except RuntimeError as error:
            # Such as a launch feature the TensorRT plugin path cannot reproduce on this GPU.
            failure = error
            break
        else:
            return float8_grouped_mm
    logger.warning("The float8 grouped GEMM plugin does not build for this GPU: %s", failure)
    return None


FLOAT8_GROUPED_MM = _register()

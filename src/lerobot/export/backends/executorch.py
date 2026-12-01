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

"""What the backends whose programs ExecuTorch runs have in common."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

from ..configs import ExportBackendConfig

if TYPE_CHECKING:
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner
    from executorch.exir import EdgeCompileConfig, ExecutorchBackendConfig, ExecutorchProgramManager
    from executorch.exir.backend.partitioner import Partitioner
    from torch import Tensor
    from torch.export import ExportedProgram

EXPORT_EXTRA = "lerobot[export]"


@dataclass
class ExecuTorchConfig(ExportBackendConfig):
    """The base of the backends that compile into ExecuTorch programs. Not a `--backend.type` itself."""

    runtime = "executorch"
    file_suffix = ".pte"
    runtime_modules: ClassVar[tuple[str, ...]] = ("executorch",)
    packages: ClassVar[tuple[str, ...]] = (EXPORT_EXTRA,)
    min_torch = "2.15"
    torch_pins = ("torch>=2.15,<2.16", "torchvision>=0.29.2,<0.30")

    def run(self, path: Path, data: Path | None, inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
        """Run the program with ExecuTorch's PyTorch bindings, each input moved where the program reads it."""
        for module in self.runtime_imports:
            importlib.import_module(module)
        from executorch.runtime import Runtime

        from lerobot.bundle.executorch import configure

        configure(self.runtime_options)
        method = Runtime.get().load_program(path, data_path=data).load_method("forward")
        meta = method.metadata
        devices = [meta.input_tensor_meta(i).device() for i in range(meta.num_inputs())]
        return tuple(method.execute([x.to(device) for x, device in zip(inputs, devices, strict=True)]))


def lower(
    program: ExportedProgram,
    partitioner: Partitioner,
    path: Path,
    compile_config: EdgeCompileConfig | None = None,
    backend_config: ExecutorchBackendConfig | None = None,
    *,
    transform: Callable[[ExportedProgram], ExportedProgram] | None = None,
) -> ExecutorchProgramManager:
    """Lower `program` with `partitioner`, what it computes from constants alone folded first, into `path`.

    An op that just builds a constant, such as position ids, may be one the backend lacks, so it stays on the
    CPU and splits the program in two, or one whose result size the GPU reads back to the host on every run.
    A backend may also take a linear layer only when its weights are constants, while attention layers slice
    theirs at run time. An optional transform can use the folded constants before partitioning.
    """
    from executorch.exir import to_edge_transform_and_lower
    from executorch.exir.passes.constant_prop_pass import constant_prop_pass

    # The trace step saved the functional form, which folding needs for a value written in place from
    # constants, as `ids[mask] = ...`.
    program = constant_prop_pass(program)
    if transform is not None:
        # Folded again, so what the transform computes from constants becomes one, and a constant it no longer
        # reads is not written into the program.
        program = constant_prop_pass(transform(program))
    compiled = to_edge_transform_and_lower(
        program,
        partitioner=[partitioner],
        compile_config=compile_config,
    ).to_executorch(backend_config)
    # Streamed piece by piece, so the program is never joined into one more copy in memory.
    with path.open("wb") as file:
        compiled.write_to_file(file)
    return compiled


def gpu_memory_config() -> ExecutorchBackendConfig:
    """Keep a program's inputs and outputs in GPU memory, so a program reads an earlier one's outputs in place."""
    from executorch.exir import ExecutorchBackendConfig
    from executorch.exir.passes.memory_planning_pass import MemoryPlanningPass
    from executorch.exir.passes.propagate_device_pass import PropagateDeviceConfig

    return ExecutorchBackendConfig(
        propagate_device_config=PropagateDeviceConfig(
            skip_h2d_for_method_inputs=True, skip_d2h_for_method_outputs=True
        ),
        enable_non_cpu_memory_planning=True,
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False, alloc_graph_output=False),
    )


def cuda_partitioner(name: str) -> CudaPartitioner:
    """The partitioner that hands ExecuTorch's CUDA backend what it takes of the part `name`.

    The backend names the part's weights file after the part.
    """
    from executorch.backends.cuda.cuda_backend import CudaBackend
    from executorch.backends.cuda.cuda_partitioner import CudaPartitioner

    return CudaPartitioner(
        [
            CudaBackend.generate_method_name_compile_spec("forward"),
            CudaBackend.generate_data_name_compile_spec(name),
        ]
    )

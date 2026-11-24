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

"""ExecuTorch programs that run on NVIDIA GPUs through TensorRT."""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from ..configs import ExportBackendConfig
from .executorch import EXPORT_EXTRA, ExecuTorchConfig, cuda_partitioner, gpu_memory_config

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.export import ExportedProgram

# Model Optimizer's FP8 config already leaves the vision towers of vision-language models unquantized, by their usual
# names. GR00T's export names its encoder `vision`. Model Optimizer 0.48 also quantizes the inputs of LayerNorm
# layers, which its next release stops doing.
FP8_KEPT = (
    {"quantizer_name": "*vision*", "enable": False},
    {"parent_class": "nn.LayerNorm", "quantizer_name": "*", "enable": False},
)

logger = logging.getLogger(__name__)

MODELOPT_SKIP_CHECK = "MODELOPT_SKIP_WEIGHT_QUANT_CHECK"


@ExportBackendConfig.register_subclass("executorch_tensorrt")
@dataclass
class ExecuTorchTensorRTConfig(ExecuTorchConfig):
    """ExecuTorch programs whose work runs on the GPU through TensorRT, NVIDIA's compiler.

    An operator TensorRT does not take runs on the GPU too, compiled by ExecuTorch's CUDA backend, which needs
    the CUDA compiler (`nvcc`) at export. A TensorRT engine runs only on the GPU model that built it, so export
    on the kind of board that will run the policy.

    `--quantize=fp8` stores weights and activations in 8-bit floats, with scales NVIDIA Model Optimizer measures on
    each part's own inputs at export. It needs a GPU of compute capability 8.9 or newer (Ada, Hopper, Blackwell,
    Jetson Thor) and `pip install 'nvidia-modelopt>=0.48'`.
    """

    device = "cuda"
    # Registers the TensorRT backend with the ExecuTorch runtime.
    runtime_imports = ("torch_tensorrt_executorch_runtime",)
    # A bundle runs its TensorRT engines one after another, so they can share one scratch buffer for
    # activations instead of holding one each.
    runtime_options = {"TensorRTBackend": {"use_shared_activation_scratch": True}}
    runtime_modules = ("executorch", "tensorrt", "torch_tensorrt_executorch_runtime")
    # TensorRT loads an engine only with the TensorRT version that built it, unless built version compatible.
    exact_runtime_modules = ("tensorrt",)
    packages = (EXPORT_EXTRA, "torch_tensorrt[executorch]")
    # The module registers `tensorrt::quantize_op`, which a part traced with --quantize=fp8 holds.
    quantizations = {"fp8": "modelopt.torch.quantization"}

    tf32: bool = True
    """Let TensorRT round the inputs of float32 matrix products and convolutions to TF32, as PyTorch does on a GPU
    with `--tf32=true`, so that a float32 policy runs faster (an ACT 1.9 times on a Jetson Orin Nano, 3.7 times on
    a Jetson Thor). Its actions move, so the bundle's check allows for it, and a recipe whose choices TF32's
    rounding can flip keeps float32: see `ExportRecipe.tf32`. `False` keeps float32 math in float32, held to the
    float32 tolerance."""

    optimization_level: Literal[0, 1, 2, 3, 4, 5] | None = None
    """How hard TensorRT searches for fast kernels when it builds an engine, from 0 to 5. `None` (the default)
    keeps TensorRT's own, 3. A lower level builds faster and with less memory, and its engines may run slower:
    on a Jetson Orin Nano, evo1's largest engine ran out of memory at the default level and built at 0."""

    def without_tf32(self) -> ExecuTorchTensorRTConfig:
        """These settings with `tf32` off."""
        return dataclasses.replace(self, tf32=False)

    def quantized(
        self, module: nn.Module, example_inputs: tuple[Tensor, ...], mode: str
    ) -> contextlib.AbstractContextManager:
        """Quantize `module` with Model Optimizer, calibrated on `example_inputs`, and return its export context."""
        import torch

        if torch.cuda.get_device_capability() < (8, 9):
            raise ValueError(
                f"--quantize={mode} needs a GPU of compute capability 8.9 or newer, not "
                f"{torch.cuda.get_device_name()}."
            )
        try:
            import modelopt.torch.quantization as mtq
            from modelopt.torch.quantization.utils import export_torch_mode
        except ImportError as error:
            raise ImportError(
                f"--quantize={mode} could not import NVIDIA Model Optimizer ({error}). If it is not "
                "installed: pip install 'nvidia-modelopt>=0.48'"
            ) from error
        config = {**mtq.FP8_DEFAULT_CFG, "quant_cfg": [*mtq.FP8_DEFAULT_CFG["quant_cfg"], *FP8_KEPT]}
        # Calibration leaves every layer in its outermost module's mode, and a part's wrapper may be in training mode.
        module.eval()
        with _parts_may_hold_nothing_to_quantize():
            mtq.quantize(module, config, forward_loop=lambda part: part(*example_inputs))
        # A quantizer that saw only zeros has a scale of 0, and TensorRT divides by it. ACT's latent input is such.
        for name, quantizer in module.named_modules():
            if not name.endswith("_quantizer") or not quantizer.is_enabled or quantizer.amax is None:
                continue
            if (quantizer.amax == 0).any():
                quantizer.disable()
        quantized = [n for n, m in module.named_modules() if n.endswith("weight_quantizer") and m.is_enabled]
        logger.info("Quantized the weights of %d layers in %s", len(quantized), mode)
        return export_torch_mode()

    def compile(
        self, program: ExportedProgram, path: Path, compile_options: Mapping[str, Any] | None = None
    ) -> Path | None:
        """Compile `program` with Torch-TensorRT and save it as an ExecuTorch program.

        It empties in place the weights that only its TensorRT engines read, so neither `program` nor a module
        that shares its weights can run afterwards. `compile_options` are Torch-TensorRT settings, added to the
        backend's own. One that the installed Torch-TensorRT does not have, or that the backend already sets,
        from its own settings or the `--backend` flags, is refused, except `deduplicate_weights`, which a part
        may turn off. Returns the weights file of the CUDA backend's part, if it has one.
        """
        import torch_tensorrt
        from torch_tensorrt import compile_and_save

        options = {
            "min_block_size": 1,
            # ExecuTorch programs run without libtorch, so a TensorRT plugin that needs it could never run.
            "fallback_pytorch_plugin_ops": True,
            # Flow-matching time embeddings are computed in float64, which TensorRT does not support.
            "truncate_double": True,
            # The part's PyTorch weights wait in host memory while TensorRT builds; on an 8 GB Jetson this
            # leaves about 600 MiB more free at the peak of the largest build.
            "offload_module_to_cpu": True,
            "disable_tf32": not self.tf32,
            # Frees each weight once the last engine that reads it is built (pytorch/TensorRT#4853), so the
            # build does not hold the weights and the engines at once. A weight that a part left to the CUDA
            # backend reads stays, since Torch-TensorRT frees only what no graph outside TensorRT reads.
            "release_weights_after_build": True,
        }
        if self.optimization_level is not None:
            options["optimization_level"] = self.optimization_level
        for name in compile_options or {}:
            # A recipe's setting must not silently replace the user's flags or what an ExecuTorch program needs.
            if name in options or name in ("output_format", "arg_inputs", "save_options"):
                raise ValueError(
                    f"The compile options of {path.stem} set {name}, which the {self.type} backend already "
                    "passes to Torch-TensorRT."
                )
            if not torch_tensorrt_has_setting(name):
                raise ValueError(
                    f"Torch-TensorRT {torch_tensorrt.__version__} has no setting {name}, which the compile "
                    f"options of {path.stem} set, and it would ignore it without a word."
                )
        options.update(compile_options or {})
        # One host copy of each weight, and of its transpose, instead of one per layer that reads it
        # (pytorch/TensorRT#4965). Unlike the settings above, a part may turn it off.
        options.setdefault("deduplicate_weights", True)
        args, _ = program.example_inputs
        # compile_and_save writes each engine to a file in the temporary directory as soon as it is built, and
        # streams the files into the program, so no engine is held in memory while it is saved.
        compile_and_save(
            program,
            str(path),
            output_format="executorch",
            arg_inputs=args,
            save_options={
                # Tracing the compiled module again would drop the engines it holds.
                "retrace": False,
                "use_cuda_graphs": True,
                # Takes what TensorRT left, so no operator falls back to a CPU kernel between GPU parts.
                "partitioners": [cuda_partitioner(path.stem)],
                "backend_config": gpu_memory_config(),
            },
            **options,
        )
        data = path.with_suffix(".ptd")
        return data if data.exists() else None


def torch_tensorrt_has_setting(name: str) -> bool:
    """Whether the installed Torch-TensorRT's compiler has the setting `name`.

    Torch-TensorRT ignores a setting it does not have without a word, so a recipe that needs a newer one asks first.
    """
    from torch_tensorrt.dynamo import CompilationSettings

    return name in {field.name for field in dataclasses.fields(CompilationSettings)}


@contextlib.contextmanager
def _parts_may_hold_nothing_to_quantize() -> Iterator[None]:
    """Let Model Optimizer quantize a part in which its config leaves no weight to quantize.

    Model Optimizer 0.48 refuses such a model, to catch a config that matches nothing. A part of a policy is often one,
    such as pi0.5's vision part, whose towers the config keeps, or a part with no linear layer. Its documented switch
    for a pipeline stage without the targeted layers is an environment variable, set here only around the call.
    """
    previous = os.environ.get(MODELOPT_SKIP_CHECK)
    os.environ[MODELOPT_SKIP_CHECK] = "1"
    try:
        yield
    finally:
        if previous is None:
            del os.environ[MODELOPT_SKIP_CHECK]
        else:
            os.environ[MODELOPT_SKIP_CHECK] = previous

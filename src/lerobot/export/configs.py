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

"""Configuration of `lerobot-export`, and the base of its compiler backends."""

from __future__ import annotations

import abc
import contextlib
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, Literal

import draccus
from packaging.version import Version

from lerobot.bundle import Target, cuda_gpus
from lerobot.configs import DatasetConfig, PreTrainedConfig, parser

if TYPE_CHECKING:
    from torch import Tensor, nn
    from torch.export import ExportedProgram


@dataclass
class ExportBackendConfig(draccus.ChoiceRegistry, abc.ABC):
    """A compiler that turns each part of a policy into one program file. Chosen with `--backend.type`.

    A backend knows its compiler, never a policy. Backends whose files the same runtime loads share that
    runtime and `lerobot-rollout` unchanged.

    **Attributes**:
        - **runtime** (`str`) -- The runtime that loads the program files, such as `executorch`.
        - **file_suffix** (`str`) -- The suffix of the program files, such as `.pte`.
        - **device** (`str`) -- The PyTorch device the parts are traced, compiled and checked on, such as
          `cuda` or `cpu`. The programs run there too, unless their compiler places the work on an
          accelerator: Core ML, MLX and QNN programs traced on `cpu`, for example, can run on a GPU, the
          Neural Engine or an NPU.
        - **runtime_imports** (`tuple[str, ...]`) -- Python modules the runtime imports before it loads the
          files, such as one that registers the compiler's kernels with the runtime.
        - **runtime_options** (`dict[str, dict[str, bool | int | str]]`) -- Settings the runtime applies
          before it loads the files. For ExecuTorch, the options of its backends, by backend name.
        - **runtime_modules** (`tuple[str, ...]`) -- Python modules the files need to load, such as
          `executorch`. The bundle records their versions as its `runtime_versions`.
        - **exact_runtime_modules** (`tuple[str, ...]`) -- The modules of `runtime_modules` the files load
          only at the version that built them, such as `tensorrt`. A bundle is refused where another version
          of one is installed.
        - **packages** (`tuple[str, ...]`) -- What to install to export with this backend, such as
          `"lerobot[export]"`.
        - **min_torch** (`str | None`) -- The oldest PyTorch whose traced programs the compiler reads, such
          as `"2.15"`. `None` takes any.
        - **torch_pins** (`tuple[str, ...]`) -- The PyTorch pins an export with this backend needs, such as
          `("torch>=2.15,<2.16", "torchvision>=0.29.2,<0.30")`. The refusal of an older PyTorch prints them
          with `packages` as one install command.
        - **quantizations** (`dict[str, str | None]`) -- The `--quantize` modes the backend offers, such as
          `fp8`, each with the Python module that registers on import the operators its parts hold, if any. The
          compile step imports it before it loads such a part. Empty for none.
    """

    runtime: ClassVar[str]
    file_suffix: ClassVar[str]
    device: ClassVar[str]
    runtime_imports: ClassVar[tuple[str, ...]] = ()
    runtime_options: ClassVar[dict[str, dict[str, bool | int | str]]] = {}
    runtime_modules: ClassVar[tuple[str, ...]] = ()
    exact_runtime_modules: ClassVar[tuple[str, ...]] = ()
    packages: ClassVar[tuple[str, ...]] = ()
    min_torch: ClassVar[str | None] = None
    torch_pins: ClassVar[tuple[str, ...]] = ()
    quantizations: ClassVar[dict[str, str | None]] = {}

    def target(self) -> Target | None:
        """The GPU the files are built on when `device` is `cuda`, since they then run only on that kind of GPU.

        `None` for every other device: files that run anywhere their runtime does, or on an accelerator the
        bundle does not check, such as a Snapdragon chip's NPU.
        """
        if self.device != "cuda":
            return None
        # Read the way the engine reads the GPU it checks, so the two compare like with like.
        gpu, compute_capability = cuda_gpus()[0]
        return Target(gpu, compute_capability)

    @property
    def tf32(self) -> bool:
        """Whether the programs may round the inputs of float32 matrix products and convolutions to TF32.

        That moves a float32 policy's actions away from its float32 arithmetic, so the bundle's default tolerance
        then allows for it. A backend that offers it makes it a setting.
        """
        return False

    def without_tf32(self) -> ExportBackendConfig:
        """These settings with `tf32` off, for a recipe whose programs stay float32 (`ExportRecipe.tf32`)."""
        return self

    @property
    def bfloat16(self) -> bool:
        """Whether the backend takes bfloat16 programs. One that does not gets them in float32."""
        return True

    @property
    def type(self) -> str:
        """The `--backend.type` name of this backend."""
        return self.get_choice_name(self.__class__)

    def check_torch(self) -> None:
        """Refuse a PyTorch older than `min_torch` before anything is traced, and say how to export."""
        if self.min_torch is None:
            return
        import torch

        installed = torch.__version__
        if Version(installed).release >= Version(self.min_torch).release:
            return
        message = (
            f"The {self.type} backend needs PyTorch {self.min_torch} or newer to export, but PyTorch {installed} "
            "is installed."
        )
        if self.torch_pins:
            pins = " ".join(f'"{pin}"' for pin in self.torch_pins + self.packages)
            message += f" Install it in this environment:\n\n    pip install {pins}\n\nThen export again."
        raise ValueError(f"{message} See https://huggingface.co/docs/lerobot/export.")

    def install_error(self, error: ImportError) -> ImportError:
        """The `ImportError` that names what to install to export with this backend, for `error`."""
        packages = " ".join(f'"{package}"' for package in self.packages)
        return ImportError(
            f"The {self.type} backend could not import what it needs ({error}). If it is not installed: "
            f"pip install {packages}. See https://huggingface.co/docs/lerobot/export."
        )

    def quantized(
        self, module: nn.Module, example_inputs: tuple[Tensor, ...], mode: str
    ) -> contextlib.AbstractContextManager:
        """Quantize the part `module` in place as `--quantize=mode` asks, and return the context to trace it in.

        `mode` is one of `quantizations`. `example_inputs` are the part's own inputs, for a mode that measures
        the range of its activations on them.
        """
        raise NotImplementedError(f"The {self.type} backend offers no quantization.")

    @abc.abstractmethod
    def compile(self, program: ExportedProgram, path: Path) -> Path | None:
        """Compile `program`, one part traced by `torch.export`, into the program file `path`.

        A part's `Part.compile_options`, if it has any, come as the keyword argument `compile_options`.

        `program.example_inputs` holds the inputs it was traced with, on the backend's device. A backend that
        empties the weights of `program` in place, which empties them in any module that shares them, says so
        in its own `compile`. Returns a second file written beside `path` that the runtime loads with the
        program, such as its weights, or `None`.
        """

    def run(self, path: Path, data: Path | None, inputs: Sequence[Tensor]) -> tuple[Tensor, ...]:
        """Run the program file `path` once on PyTorch tensors, for a recipe that checks a part on its own.

        `data` is the file `compile` returned. A backend whose programs cannot run in the export's process does
        not override this, and cannot export such a recipe.
        """
        raise NotImplementedError(f"The {self.type} backend cannot run its programs at export.")


@dataclass
class ExportConfig:
    """Configuration of `lerobot-export`."""

    # The compiler, such as `executorch_tensorrt`.
    backend: ExportBackendConfig
    # The trained policy, loaded from `--policy.path`.
    policy: PreTrainedConfig | None = None
    # The bundle folder to write. It must not exist yet. Defaults to
    # `outputs/export/<policy type>_<backend type>`.
    output_dir: Path | None = None
    # The task, for a policy that reads one. The bundle's test case runs it, and so does the bundle by default;
    # a bundle without task tokens runs only this task.
    task: str = ""
    # The dataset the policy was trained on. The bundle then takes the robot's frame from the dataset's
    # observations, through the preprocessor's renames, and the dataset's first task when `task` is empty.
    dataset: DatasetConfig | None = None
    # The largest difference allowed between the compiled actions and PyTorch's on the test case, in the
    # policy's normalized action units (robot units divided by the spread of each action in the training
    # data). Defaults to the recipe's, raised for a float32 policy whose programs round to TF32
    # (`--backend.tf32`) to what that rounding needs (0.0047 for most policies). PyTorch computes the test case
    # with TF32 off and with exact bfloat16 reductions, so that it does not depend on the GPU it is exported on.
    tolerance: float | None = None
    # For a policy whose bundle takes any task, such as pi0.5, the most tokens a task may take in the bundle.
    # Defaults to the recipe's: a little more than the longest task known at export, as far as the policy's
    # prompt has room.
    max_task_tokens: int | None = None
    # More tasks the bundle runs ready to use, beside `task` (and the dataset's, for a recipe that adds them), for a
    # policy whose bundle takes the task, such as pi0.5 or Praxis-1. Praxis-1's bundle runs only these and `task`.
    known_tasks: list[str] = field(default_factory=list)
    # Seeds the random test case.
    seed: int = 1000
    # Compute in fewer bits, with a mode the backend offers, such as `fp8` with `executorch_tensorrt`, or one the
    # policy's export recipe applies itself, such as Praxis-1's `nvfp4`.
    # The bundle is still checked against the unquantized policy, so `tolerance` must then be given.
    quantize: str | None = None
    # Pass each program its weights as inputs, which the bundle uploads once where its programs read them, rather
    # than build them into the program. The compiler then builds a program without a copy of its weights, which
    # lowers the memory the export needs. Not with a `quantize` mode of the backend, which keeps the weights in
    # modules of its own. A recipe can choose a program's weight inputs itself, whatever this option says, such as
    # weights several programs share. With TensorRT, Praxis-1's recipe chooses for its encode and sample programs, so
    # this option does not change them.
    weights_as_inputs: bool = False
    # INFO logs each step of the export and how long it took; DEBUG adds the logs of torch.export, ExecuTorch and
    # the backend's compiler.
    log_level: Literal["INFO", "DEBUG"] = "INFO"

    def __post_init__(self) -> None:
        """Check the PyTorch version, load the policy config from `--policy.path` and pick the bundle folder."""
        self.backend.check_torch()
        if self.quantize is not None and self.tolerance is None:
            raise ValueError(
                "--quantize needs --tolerance: the bundle is checked against the unquantized policy, and "
                "quantization moves the actions by more than the default tolerance allows. Pass the largest "
                "difference you accept, in normalized action units."
            )
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            yaml_overrides = parser.get_yaml_overrides("policy")
            cli_overrides = parser.get_cli_overrides("policy") or []
            self.policy = PreTrainedConfig.from_pretrained(
                policy_path,
                revision=parser.get_pretrained_revision("policy"),
                cli_overrides=yaml_overrides + cli_overrides,
            )
        if self.policy is None or self.policy.pretrained_path is None:
            raise ValueError("--policy.path is required: the trained policy to export.")
        if self.quantize is not None:
            from lerobot.policies import get_export_recipe_class

            # A policy's export recipe can apply a mode itself, on kernels of its own, that its backend does not.
            offered = (*self.backend.quantizations, *get_export_recipe_class(self.policy).quantizations)
            if self.quantize not in offered:
                raise ValueError(
                    f"The {self.backend.type} backend cannot --quantize={self.quantize}. It offers: "
                    f"{', '.join(offered) or 'none'}."
                )
        if self.max_task_tokens is not None and self.max_task_tokens < 1:
            raise ValueError(f"--max_task_tokens must be at least 1, not {self.max_task_tokens}.")
        if self.tolerance is not None and not (math.isfinite(self.tolerance) and self.tolerance >= 0):
            raise ValueError(f"--tolerance must be a finite number of at least 0, not {self.tolerance}.")
        if self.output_dir is None:
            self.output_dir = Path("outputs/export") / f"{self.policy.type}_{self.backend.type}"
        # A link to nothing counts too: the bundle could not be renamed onto it.
        if os.path.lexists(self.output_dir):
            raise FileExistsError(f"{self.output_dir} already exists. Pick another --output_dir.")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """Let `--policy.path` load the policy config."""
        return ["policy"]

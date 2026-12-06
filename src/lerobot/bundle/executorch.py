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


"""Run an ExecuTorch program (`.pte`) of a bundle."""

from __future__ import annotations

import functools
import importlib
import logging
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

TENSOR_OUTPUT = "EXECUTORCH_PYBINDINGS_TENSOR_OUTPUT"


def prepare() -> None:
    """Opt in to ExecuTorch's own result type, so running a program never loads PyTorch.

    ExecuTorch returns torch tensors by default. It reads this setting once, when its bindings load, so they load
    here and the setting is undone after: a process this one starts, such as an export, gets the default.
    """
    previous = os.environ.get(TENSOR_OUTPUT)
    os.environ[TENSOR_OUTPUT] = "executorch"
    try:
        _runtime_module()
    finally:
        if previous is None:
            del os.environ[TENSOR_OUTPUT]
        else:
            os.environ[TENSOR_OUTPUT] = previous


def configure(options: Mapping[str, Mapping[str, bool | int | str]]) -> None:
    """Set the options of ExecuTorch's backends, by backend name.

    ExecuTorch keeps them for the rest of the process, and a backend reads them when a program loads.
    """
    registry = _runtime_module().Runtime.get().backend_registry
    # Check every name first, so that a bundle naming a missing backend sets nothing that would outlive it.
    if missing := sorted(backend for backend in options if not registry.is_available(backend)):
        raise ValueError(
            f"This bundle sets options of ExecuTorch backends this machine does not have: {missing}."
        )
    for backend, values in options.items():
        registry.set_option(backend, dict(values))


def _runtime_module() -> ModuleType:
    try:
        # An ExecuTorch older than 1.6 has the module too, but not the result type a bundle reads.
        from executorch.runtime import ExecuTorchResult  # noqa: F401
    except ImportError as error:
        raise ImportError(
            f"This bundle could not import ExecuTorch 1.6, which runs it ({error}). If it is not installed: "
            "pip install 'lerobot[export]', on Linux (x86_64, aarch64), Windows (x86_64) or an Apple "
            "Silicon Mac, the platforms it has wheels for."
        ) from error
    return importlib.import_module("executorch.runtime")


# The dtypes NumPy lacks, whose values a bundle keeps as their bits.
_BIT_DTYPES = ("bfloat16", "float8_e4m3fn", "float8_e5m2")


class ExecuTorchProgram:
    """The `forward` method of a `.pte` program.

    A program places each of its inputs on the CPU or on a GPU, as its backend compiled it. NumPy inputs
    are copied where the program reads them, and outputs stay where the program writes them.

    Args:
        path (`Path`):
            The program file.
        data (`Path`, *optional*):
            The file that holds the program's weights, for a backend that keeps them apart.
    """

    def __init__(self, path: Path, data: Path | None = None):
        """Load the program at `path`."""
        runtime = _runtime_module()
        self._from_host = runtime.ExecuTorchResult.from_host
        try:
            self._method = runtime.Runtime.get().load_program(path, data_path=data).load_method("forward")
        except RuntimeError as error:
            raise RuntimeError(f"ExecuTorch could not load {path.name}: {error}") from error
        meta = self._method.metadata
        self._devices = [meta.input_tensor_meta(i).device() for i in range(meta.num_inputs())]
        self._dtypes = [meta.input_tensor_meta(i).dtype_name() for i in range(meta.num_inputs())]
        bit_devices = {
            dtype: device
            for device, dtype in zip(self._devices, self._dtypes, strict=True)
            if dtype in _BIT_DTYPES and device != "cpu"
        }
        # Asked per dtype: an ExecuTorch can pass bfloat16 to a program on its own, yet not float8.
        self._through_torch = {
            dtype for dtype, device in bit_devices.items() if not _passes_bits(self._from_host, device, dtype)
        }
        # The bundle's folder, which the engine names as the program loads: a program may sit in a folder of its own.
        # Here, since the runtime module imports this one.
        from .runtime import BUNDLE_FOLDER

        self._folder = BUNDLE_FOLDER.get() or path.parent.resolve()

    def __call__(self, *inputs: Any) -> tuple[Any, ...]:
        """Run the program; its outputs stay where it writes them."""
        return tuple(
            self._method.execute(
                [self._place(*input) for input in zip(inputs, self._devices, self._dtypes, strict=True)]
            )
        )

    def to_numpy(self, value: Any) -> np.ndarray:
        """An output, or a value `place` uploaded through PyTorch, as a host array."""
        if not hasattr(value, "to_host"):
            # A torch tensor, from `place` or from bindings that loaded before `prepare` and return torch tensors.
            if str(value.dtype).removeprefix("torch.") in _BIT_DTYPES:
                return _download_bits(value)
            return value.cpu().numpy()
        return np.asarray(value if str(value.device) == "cpu" else value.to_host())

    def place(self, index: int, value: Any) -> Any:
        """`value` copied where input `index` reads it, once."""
        return self._place(value, self._devices[index], self._dtypes[index])

    def _place(self, value: Any, device: str, dtype: str) -> Any:
        if not isinstance(value, np.ndarray):
            if str(value.device) == device:
                return value
            # The runtime hands a program whatever memory an input is in, so an output of another
            # program on another device is copied through the host first.
            value = self.to_numpy(value)
        # Not `np.ascontiguousarray`, which makes a scalar a vector of one value that ExecuTorch refuses.
        value = np.require(value, requirements="C")
        if device == "cpu":
            return value
        index = int(device.removeprefix("cuda:"))
        if dtype in _BIT_DTYPES and value.dtype.kind == "u":
            # NumPy has no bfloat16 or float8, so a bundle keeps a value of such a dtype, such as a weight, as its bits.
            if dtype in self._through_torch:
                _import_torch(self._folder)
                return _upload_bits(value, dtype, device)
            return self._from_host(value, index, dtype=dtype)
        return self._from_host(value, index)


@functools.cache
def _passes_bits(from_host: Any, device: str, dtype: str) -> bool:
    """Whether ExecuTorch passes a value of `dtype`, kept as its bits, to a program on its own.

    Asked once, with a value of one element, the way a program reads it: uploaded by `ExecuTorchResult.from_host`,
    which takes no dtype before pytorch/executorch#24321, then read through DLPack, which has no float8 before
    pytorch/executorch#25098.
    """
    bits: np.ndarray = np.zeros(1, np.uint16 if dtype == "bfloat16" else np.uint8)
    try:
        from_host(bits, int(device.removeprefix("cuda:")), dtype=dtype).__dlpack__()
    except (TypeError, ValueError):
        logger.warning(
            "This ExecuTorch cannot pass %s values to a program on its own, so the bundle imports PyTorch when it "
            "uploads one from the host. A newer ExecuTorch, a nightly today, has pytorch/executorch#24321 and "
            "#25098 and passes them without PyTorch.",
            dtype,
        )
        return False
    return True


def _upload_bits(bits: np.ndarray, dtype: str, device: str) -> Any:
    """`bits` copied to `device` as a torch tensor of `dtype`, which ExecuTorch 1.6.0 takes as an input."""
    torch = importlib.import_module("torch")
    return torch.from_numpy(bits).view(getattr(torch, dtype)).to(device)


def _import_torch(folder: Path) -> None:
    """Import PyTorch to upload a value, never from `folder`, the bundle's: checked as a bundle's own modules are."""
    if "torch" in sys.modules:
        return
    # Here, since the runtime module imports this one.
    from .runtime import _loads_from, off_search_path

    with off_search_path(folder):
        if _loads_from("torch", folder):
            raise ValueError(
                "PyTorch, which uploads this bundle's bfloat16 and float8 inputs, would load from the bundle folder. "
                "A bundle runs only installed modules."
            )
        importlib.import_module("torch")


def _download_bits(tensor: Any) -> np.ndarray:
    """The bits of `tensor`, a torch tensor of a dtype NumPy lacks, in host memory."""
    # Loaded, since the tensor exists, so nothing imports while the bundle's folder may be on the module search path.
    torch = sys.modules["torch"]
    return tensor.view(torch.uint16 if tensor.element_size() == 2 else torch.uint8).cpu().numpy()

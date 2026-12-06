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


"""Load a bundle's program files, by the runtime its manifest names."""

from __future__ import annotations

import contextlib
import contextvars
import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from . import executorch


class Program(Protocol):
    """One compiled program, loaded by its runtime."""

    def __call__(self, *inputs: Any) -> tuple[Any, ...]:
        """Run the program once.

        Inputs are what `place` returned, or outputs of an earlier program of the same runtime. Outputs stay
        where the program left them, for example in GPU memory, so that the next program reads them without a
        copy.
        """
        ...

    def to_numpy(self, value: Any) -> np.ndarray:
        """`value`, an output of this program, as a NumPy array in host memory."""
        ...

    def place(self, index: int, value: Any) -> Any:
        """`value` where input `index` reads it, to pass on every run without another copy.

        `value` is a NumPy array, or what `place` of a program of the same runtime returned, which stays as it is
        where it already is.
        """
        ...


@dataclass(frozen=True)
class Runtime:
    """How to load the program files of one runtime.

    Args:
        load (`Callable[[Path, Path | None], Program]`):
            Loads a program file, with its data file if the manifest names one, while the bundle's folder is off
            the module search path.
        prepare (`Callable[[], None]`, *optional*):
            Runs before the programs load, and before the manifest's `runtime_imports` import when the
            runtime is registered before them. It may run more than once.
        configure (`Callable[[Mapping[str, Mapping[str, bool | int | str]]], None]`, *optional*):
            Applies the manifest's `runtime_options`, after its `runtime_imports` import and before the
            programs load. It runs on each load of a bundle that sets options, so it may run more than once,
            with other options. It should check what it can before it applies any, such as that every backend
            it names exists. `None` for a runtime that takes no options; it refuses a bundle that sets some.
    """

    load: Callable[[Path, Path | None], Program]
    prepare: Callable[[], None] = lambda: None
    configure: Callable[[Mapping[str, Mapping[str, bool | int | str]]], None] | None = None


RUNTIMES: dict[str, Runtime] = {
    "executorch": Runtime(executorch.ExecuTorchProgram, executorch.prepare, executorch.configure)
}
"""The runtimes by name: the ones LeRobot has, and the ones modules added with `register_runtime`."""


def register_runtime(name: str, runtime: Runtime) -> None:
    """Add a runtime, from a module a manifest names in `runtime_imports`.

    Registering must not load the runtime's native code: that waits for `prepare` and `load`.
    """
    if name in RUNTIMES:
        raise ValueError(f"A runtime named {name!r} is already registered.")
    RUNTIMES[name] = runtime


def prepare_runtime(
    runtime: str,
    modules: Sequence[str],
    options: Mapping[str, Mapping[str, bool | int | str]] | None = None,
    folder: Path | None = None,
) -> Runtime:
    """Get the runtime named `runtime` ready, import the modules a bundle needs, and return the runtime.

    `folder`, the bundle's, is off the module search path the whole time, so that a file the bundle ships
    cannot load in place of an installed module, whichever folder Python started in. A module the bundle
    names is refused when it would still load from inside `folder`, as `<folder name>.<module>` does when
    the folder above it is on the path.

    The runtime prepares before the modules import, since a module may load native code that reads what
    `prepare` set. One that a module registers prepares once the modules are imported. The bundle's
    `options` apply last, since a module may add what they set.
    """
    folder = None if folder is None else folder.resolve()
    with off_search_path(folder):
        registered_early = runtime in RUNTIMES
        if registered_early:
            RUNTIMES[runtime].prepare()
        for module in modules:
            if folder is not None and _loads_from(module, folder):
                raise ValueError(
                    f"This bundle names the Python module {module!r}, which would load from the bundle "
                    "folder. A bundle runs only installed modules."
                )
            try:
                importlib.import_module(module)
            except ImportError as error:
                raise ImportError(
                    f"This bundle could not import the Python module {module!r}, which loads its programs "
                    f"({error}). If it is not installed: install it the way the export guide says for the "
                    "backend that wrote the bundle, https://huggingface.co/docs/lerobot/export"
                ) from error
        if runtime not in RUNTIMES:
            raise ValueError(f"Unknown runtime {runtime!r}; this version of LeRobot runs {sorted(RUNTIMES)}.")
        if not registered_early:
            RUNTIMES[runtime].prepare()
        if options:
            configure = RUNTIMES[runtime].configure
            if configure is None:
                raise ValueError(
                    f"This bundle sets options of the {runtime!r} runtime, which takes none. Upgrade the "
                    "package that adds the runtime."
                )
            configure(options)
    return RUNTIMES[runtime]


# The folder `off_search_path` keeps off the module search path, for a program that imports a module after it loads,
# as ExecuTorch imports PyTorch at its first upload: it checks the whole bundle, not only the program's own folder.
BUNDLE_FOLDER: contextvars.ContextVar[Path | None] = contextvars.ContextVar("BUNDLE_FOLDER", default=None)


@contextlib.contextmanager
def off_search_path(folder: Path | None) -> Iterator[None]:
    """Keep `folder`, a bundle's, off the module search path, so its files cannot load as installed modules.

    `BUNDLE_FOLDER` names it meanwhile.
    """
    removed = [] if folder is None else _leave_search_path(folder)
    # Not an argument of `Runtime.load(path, data)`, the signature every runtime implements.
    token = BUNDLE_FOLDER.set(None if folder is None else folder.resolve())
    try:
        yield
    finally:
        BUNDLE_FOLDER.reset(token)
        for index, entry in removed:
            sys.path.insert(index, entry)


def _leave_search_path(folder: Path) -> list[tuple[int, str]]:
    """Take the entries of `sys.path` at or in `folder` off it, and return them with their places.

    An empty entry is the current folder.
    """
    folder = folder.resolve()
    removed = [
        (index, entry) for index, entry in enumerate(sys.path) if Path(entry).resolve().is_relative_to(folder)
    ]
    for index, _ in reversed(removed):
        del sys.path[index]
    return removed


def _loads_from(module: str, folder: Path) -> bool:
    """Whether `module`, or a package it is in, would load from inside `folder`, a resolved path.

    Each package is looked up before the next part of the name, since finding a submodule imports its package.
    """
    parts = module.split(".")
    for end in range(1, len(parts) + 1):
        spec = importlib.util.find_spec(".".join(parts[:end]))
        if spec is None:
            return False
        places = list(spec.submodule_search_locations or [])
        if spec.has_location and spec.origin is not None:
            places.append(spec.origin)
        if any(Path(place).resolve().is_relative_to(folder) for place in places):
            return True
    return False

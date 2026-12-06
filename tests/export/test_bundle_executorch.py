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

"""The ExecuTorch runtime of a bundle."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch
from packaging.requirements import Requirement

from lerobot.bundle import executorch
from tests.export.backends import needs_executorch


@pytest.mark.parametrize("preset", [None, "torch"])
def test_executorch_returns_its_own_results_without_changing_the_environment(tmp_path, preset):
    # A stand-in for ExecuTorch's bindings that prints the setting they load with.
    (tmp_path / "executorch").mkdir()
    (tmp_path / "executorch" / "__init__.py").write_text("")
    (tmp_path / "executorch" / "runtime.py").write_text(
        f"import os\nExecuTorchResult = None\nprint('loaded with', os.environ.get({executorch.TENSOR_OUTPUT!r}))\n"
    )
    env = {name: value for name, value in os.environ.items() if name != executorch.TENSOR_OUTPUT}
    if preset is not None:
        env[executorch.TENSOR_OUTPUT] = preset
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    code = (
        "import os\nfrom lerobot.bundle import executorch\nexecutorch.prepare()\n"
        "print('then', os.environ.get(executorch.TENSOR_OUTPUT))"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    # The bindings load while the setting holds; a process started later, such as an export, gets PyTorch's tensors.
    assert result.stdout.splitlines() == ["loaded with executorch", f"then {preset}"]


def test_without_executorch_the_bundle_says_why_how_and_where_to_install_it(monkeypatch):
    # On a platform the export extra does not cover, installing it brings no ExecuTorch.
    monkeypatch.setitem(sys.modules, "executorch.runtime", None)
    message = (
        r"which runs it \(.*None in sys\.modules\)\. "
        r".*'lerobot\[export\]', on Linux .* Apple Silicon"
    )
    with pytest.raises(ImportError, match=message) as error:
        executorch.prepare()
    project = tomllib.loads((Path(__file__).parents[2] / "pyproject.toml").read_text())["project"]
    extra = Requirement(re.search(r"pip install '([^']+)'", str(error.value)).group(1))
    assert extra.name == project["name"] and extra.extras <= set(project["optional-dependencies"])


@needs_executorch
def test_a_scalar_input_keeps_its_rank(tmp_path):
    from executorch import exir

    class Double(torch.nn.Module):
        def forward(self, x):
            return x * 2

    program = exir.to_edge(torch.export.export(Double(), (torch.tensor(3.0),))).to_executorch()
    (tmp_path / "double.pte").write_bytes(program.buffer)
    double = executorch.ExecuTorchProgram(tmp_path / "double.pte")
    assert double.to_numpy(double(np.array(3.0, np.float32))[0]).tolist() == 6.0


def test_an_input_given_as_bits_is_uploaded_in_its_own_dtype():
    """NumPy has no bfloat16 or float8, so a bundle keeps such a constant, such as a weight, as its bits."""
    calls = []
    program = executorch.ExecuTorchProgram.__new__(executorch.ExecuTorchProgram)
    program._from_host = lambda value, index, **dtype: calls.append((value.dtype, index, dtype))
    program._dtypes = ["bfloat16", "float32", "float8_e4m3fn", "uint8", "bool", "float8_e5m2"]
    program._devices = ["cuda:1"] * 6
    program.place(0, np.zeros(2, np.uint16))
    program.place(1, np.zeros(2, np.float32))
    program.place(2, np.zeros(2, np.uint8))
    program.place(3, np.zeros(2, np.uint8))
    # Unsigned, under another name, yet not the bits of a dtype NumPy lacks.
    program.place(4, np.zeros(2, np.uint8))
    program.place(5, np.zeros(2, np.uint8))
    assert calls == [
        (np.uint16, 1, {"dtype": "bfloat16"}),
        (np.float32, 1, {}),
        (np.uint8, 1, {"dtype": "float8_e4m3fn"}),
        (np.uint8, 1, {}),
        (np.uint8, 1, {}),
        (np.uint8, 1, {"dtype": "float8_e5m2"}),
    ]


def test_bfloat16_bits_need_an_executorch_whose_from_host_takes_a_dtype():
    def from_host(value, index):
        raise AssertionError("not reached")

    program = executorch.ExecuTorchProgram.__new__(executorch.ExecuTorchProgram)
    program._from_host, program._devices, program._dtypes = from_host, ["cuda:0"], ["bfloat16"]
    with pytest.raises(RuntimeError, match="from_host takes a dtype"):
        program.place(0, np.zeros(2, np.uint16))


def test_an_executorch_older_than_1_6_gets_the_install_hint_and_the_environment_back(tmp_path):
    # A stand-in with `executorch.runtime`, but without the result type that ExecuTorch 1.6 added.
    (tmp_path / "executorch").mkdir()
    (tmp_path / "executorch" / "__init__.py").write_text("")
    (tmp_path / "executorch" / "runtime.py").write_text("")
    env = {name: value for name, value in os.environ.items() if name != executorch.TENSOR_OUTPUT}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(tmp_path), env.get("PYTHONPATH")]))
    code = (
        "import os\nfrom lerobot.bundle import executorch\ntry:\n    executorch.prepare()\n"
        "except ImportError as error:\n    print(error)\nprint('then', os.environ.get(executorch.TENSOR_OUTPUT))"
    )
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert "ExecuTorch 1.6" in result.stdout
    assert result.stdout.splitlines()[-1] == "then None"

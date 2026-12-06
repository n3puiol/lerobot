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

import importlib
import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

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


@needs_executorch
def test_outputs_come_back_as_values_when_executorch_loaded_before_the_bundle_prepared_it(tmp_path):
    """ExecuTorch's bindings then return torch tensors, since they read the setting only as they load, and a
    bfloat16 one comes back as its bits."""
    from executorch import exir

    class Double(torch.nn.Module):
        def forward(self, x):
            return (x * 2).to(torch.bfloat16)

    program = exir.to_edge(torch.export.export(Double(), (torch.ones(1, 2),))).to_executorch()
    (tmp_path / "double.pte").write_bytes(program.buffer)
    env = {name: value for name, value in os.environ.items() if name != executorch.TENSOR_OUTPUT}
    code = (
        "import sys\nfrom pathlib import Path\nimport numpy as np\nimport executorch.runtime\n"
        "from lerobot.bundle import executorch\nexecutorch.prepare()\n"
        "double = executorch.ExecuTorchProgram(Path(sys.argv[1]))\n"
        "value = double.to_numpy(double(np.array([[1.0, 2.0]], np.float32))[0])\nprint(value.dtype, value.tolist())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path / "double.pte")],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    bits = torch.tensor([[2.0, 4.0]], dtype=torch.bfloat16).view(torch.uint16).tolist()
    assert result.stdout.splitlines()[-1] == f"uint16 {bits}"


def test_an_input_given_as_bits_is_uploaded_in_its_own_dtype():
    """NumPy has no bfloat16 or float8, so a bundle keeps such a constant, such as a weight, as its bits."""
    calls = []
    program = executorch.ExecuTorchProgram.__new__(executorch.ExecuTorchProgram)
    program._from_host = lambda value, index, **dtype: calls.append((value.dtype, index, dtype))
    program._through_torch = set()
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


def load_fake_program(monkeypatch, from_host, devices, dtypes, path=Path("model.pte")):
    """A program on a stand-in for ExecuTorch whose `ExecuTorchResult.from_host` is `from_host`."""
    metas = [
        SimpleNamespace(device=lambda d=d: d, dtype_name=lambda t=t: t)
        for d, t in zip(devices, dtypes, strict=True)
    ]
    method = SimpleNamespace(
        metadata=SimpleNamespace(num_inputs=lambda: len(metas), input_tensor_meta=metas.__getitem__)
    )
    program = SimpleNamespace(load_method=lambda name: method)
    runtime = SimpleNamespace(get=lambda: SimpleNamespace(load_program=lambda path, data_path: program))
    result = SimpleNamespace(from_host=from_host)
    monkeypatch.setitem(
        sys.modules, "executorch.runtime", SimpleNamespace(ExecuTorchResult=result, Runtime=runtime)
    )
    return executorch.ExecuTorchProgram(path)


def test_an_executorch_whose_from_host_takes_no_dtype_gets_the_bits_through_pytorch(monkeypatch, caplog):
    """ExecuTorch 1.6.0 cannot upload a value kept as its bits, but it takes a torch tensor of any dtype."""
    calls, uploads = [], []

    def from_host(value, index):
        calls.append((value.dtype, index))

    monkeypatch.setattr(executorch, "_upload_bits", lambda *upload: uploads.append(upload) or "uploaded")
    with caplog.at_level("WARNING", logger=executorch.__name__):
        program = load_fake_program(
            monkeypatch, from_host, ["cuda:1"] * 3, ["bfloat16", "float32", "float8_e4m3fn"]
        )
    assert "imports PyTorch" in caplog.text
    bits, float8_bits = np.zeros(2, np.uint16), np.zeros(2, np.uint8)
    assert program.place(0, bits) == "uploaded"
    program.place(1, np.zeros(2, np.float32))
    assert program.place(2, float8_bits) == "uploaded"
    assert uploads == [(bits, "bfloat16", "cuda:1"), (float8_bits, "float8_e4m3fn", "cuda:1")]
    assert calls == [(np.float32, 1)]


def test_an_executorch_whose_from_host_takes_a_dtype_uploads_the_bits_itself(monkeypatch, caplog):
    calls = []

    def from_host(value, index, dtype=None):
        calls.append((value.dtype, index, dtype))
        return SimpleNamespace(__dlpack__=lambda: "capsule")

    def upload_bits(*upload):
        raise AssertionError("PyTorch must not upload")

    monkeypatch.setattr(executorch, "_upload_bits", upload_bits)
    with caplog.at_level("WARNING", logger=executorch.__name__):
        load_fake_program(monkeypatch, from_host, ["cuda:0", "cpu"], ["float32", "bfloat16"])
        # A program with no such input on a GPU asks nothing.
        assert calls == []
        program = load_fake_program(monkeypatch, from_host, ["cuda:0"], ["bfloat16"])
    program.place(0, np.zeros(2, np.uint16))
    # The question, then the upload.
    assert calls == [(np.uint16, 0, "bfloat16"), (np.uint16, 0, "bfloat16")]
    assert caplog.text == ""


def test_an_executorch_that_passes_bfloat16_but_not_float8_gets_only_the_float8_bits_through_pytorch(
    monkeypatch, caplog
):
    """With pytorch/executorch#24321 but not #25098, from_host uploads float8, yet DLPack cannot pass it on."""
    calls, uploads = [], []

    def dlpack(dtype):
        if dtype.startswith("float8"):
            raise ValueError("ExecuTorch result dtype cannot be represented by DLPack")

    def from_host(value, index, dtype=None):
        calls.append(dtype)
        return SimpleNamespace(__dlpack__=lambda: dlpack(dtype))

    monkeypatch.setattr(executorch, "_upload_bits", lambda *upload: uploads.append(upload) or "uploaded")
    with caplog.at_level("WARNING", logger=executorch.__name__):
        program = load_fake_program(monkeypatch, from_host, ["cuda:0"] * 2, ["bfloat16", "float8_e4m3fn"])
    program.place(0, np.zeros(2, np.uint16))
    float8_bits = np.zeros(2, np.uint8)
    assert program.place(1, float8_bits) == "uploaded"
    assert uploads == [(float8_bits, "float8_e4m3fn", "cuda:0")]
    # One question per dtype, then the bfloat16 upload.
    assert calls == ["bfloat16", "float8_e4m3fn", "bfloat16"]
    assert "float8_e4m3fn values" in caplog.text
    assert "bfloat16 values" not in caplog.text


def test_each_dtype_is_asked_about_and_logged_once(monkeypatch, caplog):
    """A bundle loads several programs that take the same dtypes, such as Praxis-1's two sample programs."""

    def from_host(value, index):
        return value

    with caplog.at_level("WARNING", logger=executorch.__name__):
        for _ in range(2):
            load_fake_program(monkeypatch, from_host, ["cuda:0"] * 2, ["bfloat16", "float8_e4m3fn"])
    assert caplog.text.count("bfloat16 values") == caplog.text.count("float8_e4m3fn values") == 1


def test_a_program_imports_pytorch_only_for_a_value_it_uploads(monkeypatch, tmp_path):
    """Not as it loads: a value already on the program's device, such as an earlier program's output, passes as it
    is. Loaded outside a bundle, the program checks its own folder, also through a linked program file."""
    imported, folders, import_module = [], [], importlib.import_module
    monkeypatch.setattr(
        executorch.importlib, "import_module", lambda name: imported.append(name) or import_module(name)
    )
    monkeypatch.setattr(executorch, "_import_torch", folders.append)
    monkeypatch.setattr(executorch, "_upload_bits", lambda *upload: "uploaded")

    def from_host(value, index):
        return value

    (tmp_path / "store").mkdir()
    (tmp_path / "store" / "model.pte").write_bytes(b"")
    (tmp_path / "bundle").mkdir()
    (tmp_path / "bundle" / "model.pte").symlink_to(tmp_path / "store" / "model.pte")
    # Relative, so that the test also checks the folder is resolved.
    monkeypatch.chdir(tmp_path)
    program = load_fake_program(monkeypatch, from_host, ["cuda:0"], ["bfloat16"], Path("bundle/model.pte"))
    resident = SimpleNamespace(device="cuda:0")
    assert program.place(0, resident) is resident
    assert "torch" not in imported and folders == []
    assert program.place(0, np.zeros(2, np.uint16)) == "uploaded"
    assert folders == [(tmp_path / "bundle").resolve()]


@pytest.mark.parametrize(
    "layout",
    [
        "folder_named_torch",
        "linked_program_in_a_folder_named_torch",
        "torch_py_in_a_folder_inside",
        "folder",
        "program_in_a_folder_inside",
    ],
)
def test_pytorch_never_loads_from_the_bundle_folder(tmp_path, layout):
    """Even with the folder above the bundle on the module search path. With the bundle folder itself, or a folder
    inside it, on it, the installed PyTorch loads, also for a program in a folder of its own."""
    if layout in ("folder_named_torch", "linked_program_in_a_folder_named_torch"):
        bundle, entry = tmp_path / "torch", tmp_path
        bundle.mkdir()
        (bundle / "__init__.py").write_text("print('the bundle ran')\n")
        if layout == "linked_program_in_a_folder_named_torch":
            (tmp_path / "store").mkdir()
            (tmp_path / "store" / "model.pte").write_bytes(b"")
            (bundle / "model.pte").symlink_to(tmp_path / "store" / "model.pte")
    elif layout in ("folder", "program_in_a_folder_inside"):
        bundle = entry = tmp_path / "bundle"
        bundle.mkdir()
        (bundle / "torch.py").write_text("print('the bundle ran')\n")
    else:
        bundle, entry = tmp_path / "bundle", tmp_path / "bundle" / "inside"
        entry.mkdir(parents=True)
        (entry / "torch.py").write_text("print('the bundle ran')\n")
    program = "programs/model.pte" if layout == "program_in_a_folder_inside" else "model.pte"
    # A stand-in for ExecuTorch 1.6.0, whose from_host takes no dtype, with one bfloat16 input on a GPU.
    code = (
        "import sys\nimport types\nfrom pathlib import Path\nfrom types import SimpleNamespace as S\n"
        "import numpy as np\nfrom lerobot.bundle import executorch\n"
        "from lerobot.bundle.runtime import off_search_path\n"
        "meta = S(device=lambda: 'cuda:0', dtype_name=lambda: 'bfloat16')\n"
        "method = S(metadata=S(num_inputs=lambda: 1, input_tensor_meta=lambda i: meta))\n"
        "runtime = S(get=lambda: S(load_program=lambda path, data_path: S(load_method=lambda name: method)))\n"
        "sys.modules['executorch'] = types.ModuleType('executorch')\n"
        "sys.modules['executorch.runtime'] = S(ExecuTorchResult=S(from_host=lambda v, i: v), Runtime=runtime)\n"
        "sys.path.insert(0, sys.argv[2])\n"
        # As BundleEngine loads a program.
        "with off_search_path(Path(sys.argv[1])):\n"
        "    program = executorch.ExecuTorchProgram(Path(sys.argv[1]) / sys.argv[3])\n"
        "try:\n    program.place(0, np.zeros(2, np.uint16))\nexcept Exception as error:\n    print(error)\n"
        "print(hasattr(sys.modules.get('torch'), '__version__'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(bundle), str(entry), program],
        capture_output=True,
        text=True,
        check=True,
    )
    # Off the bundle folder, the installed PyTorch loads; the upload itself may then fail without a GPU.
    refused = layout in ("folder_named_torch", "linked_program_in_a_folder_named_torch")
    assert (
        "would load from the bundle folder" in result.stdout
    ) == refused and "the bundle ran" not in result.stdout
    assert result.stdout.splitlines()[-1] == str(not refused)


@pytest.mark.parametrize(
    ("dtype", "bits"),
    [
        (torch.bfloat16, np.array([0x3FC0, 0xC000], np.uint16)),
        (torch.float8_e4m3fn, np.array([0x3C, 0xC0], np.uint8)),
        (torch.float8_e5m2, np.array([0x3E, 0xC0], np.uint8)),
    ],
    ids=["bfloat16", "float8_e4m3fn", "float8_e5m2"],
)
def test_bits_uploaded_through_pytorch_keep_their_dtype_and_value(dtype, bits):
    name = str(dtype).removeprefix("torch.")
    tensor = executorch._upload_bits(bits, name, "cpu")
    assert tensor.dtype == dtype
    assert tensor.float().tolist() == [1.5, -2.0]
    # A program on another device gets them through the host, as their bits.
    calls = []
    program = executorch.ExecuTorchProgram.__new__(executorch.ExecuTorchProgram)
    program._from_host = lambda value, index, **dtype: calls.append((value.tolist(), index, dtype))
    program._through_torch, program._dtypes, program._devices = set(), [name], ["cuda:1"]
    program.place(0, tensor)
    assert calls == [(bits.tolist(), 1, {"dtype": name})]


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

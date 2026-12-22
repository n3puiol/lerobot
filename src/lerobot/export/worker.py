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

"""The steps of `lerobot-export` that use PyTorch, each run in a process of its own.

`lerobot-export` never imports PyTorch. It runs `python -m lerobot.export.worker <request.json>` once to trace
the policy's parts, then once per program to compile it (on a CUDA device, for a policy that takes a noise,
also the program that draws it), and once more for each part the recipe checks on its own. Each step ends with
its process, so the memory it used is back with the system before the next step starts, which is what lets a
large policy export on a small board. A request is a JSON object naming its `step` and the `result` file to
write.
"""

import contextlib
import importlib
import json
import logging
import sys
import uuid
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import draccus
import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.utils._pytree import tree_map

from lerobot.bundle import (
    NOISE,
    Bundle,
    BundleManifest,
    ProgramFiles,
    ProgramRun,
    TaskTokens,
    runtime_versions,
)
from lerobot.configs import PreTrainedConfig, parser
from lerobot.policies import get_export_recipe_class
from lerobot.utils import init_logging, register_third_party_plugins
from lerobot.utils.robot_utils import MOTOR_CHANNEL_SUFFIXES

from . import backends  # noqa: F401
from .bundle import write_bundle
from .configs import ExportBackendConfig, ExportConfig
from .recipe import (
    PROGRAM_FLOOR_FACTOR,
    ExportRecipe,
    Part,
    ProgramCheck,
    reduced_bfloat16_reductions,
)

# By name: run with `python -m`, this module is `__main__`, which is not a LeRobot logger.
logger = logging.getLogger("lerobot.export.worker")


def _robot_action_names(names: list[str] | None) -> list[str] | None:
    """The checkpoint's action names if they are a robot's, which `lerobot-rollout` matches by name.

    A robot's actions are position and velocity channels, so names without `.pos` or `.vel` (Cosmos3 names
    its channels by type, `pos_0`) match no robot: the robot is then matched by the number of actions, as for
    a PyTorch policy. A checkpoint can also save an empty list, which names no actions.
    """
    return names if names and all(name.endswith(MOTOR_CHANNEL_SUFFIXES) for name in names) else None


class _DrawNoise(torch.nn.Module):
    """The starting noise of the runs, standard normal, drawn on the device the program runs on."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: str):
        super().__init__()
        self.shape = shape
        self.dtype = dtype
        self.device = device

    def forward(self) -> torch.Tensor:
        return torch.randn(self.shape, dtype=self.dtype, device=self.device)


def set_log_level(level: str) -> None:
    """Log LeRobot's lines from `level` up.

    At INFO other libraries log only their warnings. DEBUG adds every library's logs, such as those of ExecuTorch
    and of the backend's compiler, and the INFO logs of torch.export and Inductor.
    """
    init_logging(console_level=level)
    logging.getLogger("lerobot").setLevel(level)
    if level == "INFO":
        # A compiler's own INFO lines, such as one per node Torch-TensorRT converts, would bury the export's steps.
        logging.getLogger().setLevel(logging.WARNING)
    else:
        # PyTorch's loggers print through handlers of their own, only warnings unless asked. Its other logs, such
        # as every graph or DEBUG, run to thousands of lines for even a tiny policy: TORCH_LOGS asks for them.
        torch._logging.set_logs(export=logging.INFO, inductor=logging.INFO)


def trace_step(request: dict[str, Any]) -> dict[str, Any]:
    """Parse the command line `request["args"]`, trace and save each part, and write the rest of the bundle.

    The bundle goes into a new folder beside the output folder. The file `request["folders"]` names the
    folders the step makes there, and the parents of the output folder it makes. Returns the bundle folder,
    its manifest, what is left to compile with the compile options of its parts, and the parts to check on their
    own, whose checks wait beside their traced programs.
    """
    argv = sys.argv
    # `--help` and parsing errors name the command the user ran.
    sys.argv = ["lerobot-export", *request["args"]]
    try:
        # cuBLAS picks reduced precision split reductions for some bfloat16 matmul shapes, most on GB10, so the
        # reference the test case holds would otherwise depend on the GPU it was traced on.
        with reduced_bfloat16_reductions(False):
            return cast(Callable[[dict[str, Any]], dict[str, Any]], _trace)(request)
    finally:
        sys.argv = argv


@parser.wrap()
def _trace(cfg: ExportConfig, request: dict[str, Any]) -> dict[str, Any]:
    set_log_level(cfg.log_level)
    output_dir = cast(Path, cfg.output_dir)
    tag = uuid.uuid4().hex[:8]
    folder = output_dir.parent / f".{output_dir.name}-{tag}"
    # The traced parts wait here, beside the bundle, until they are compiled.
    traced = output_dir.parent / f".{output_dir.name}-traced-{tag}"
    # Deepest first, so each is empty by the time it is removed.
    parents = [path for path in (output_dir.parent, *output_dir.parent.parents) if not path.exists()]
    folders = {"made": [str(folder), str(traced)], "parents": [str(path) for path in parents]}
    # Named before any is made, so that lerobot-export removes them however this step ends.
    Path(request["folders"]).write_text(json.dumps(folders))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Made the way the output folder it becomes would be, so the bundle gets the usual permissions.
    folder.mkdir()
    traced.mkdir(mode=0o700)
    recipe = get_export_recipe_class(cast(PreTrainedConfig, cfg.policy)).load(cfg)
    if cfg.backend.tf32 and not recipe.tf32:
        logger.info("The %s recipe keeps its programs in float32, without TF32.", recipe.config.type)
        # The compile steps take the backend's settings from this step.
        cfg.backend = cfg.backend.without_tf32()
    programs: dict[str, ProgramFiles] = {}
    runs: list[ProgramRun] = []
    checks: list[str] = []
    compile_options: dict[str, dict[str, Any]] = {}
    operator_modules: dict[str, list[str]] = {}
    weights: dict[str, Tensor] = {}
    weight_names: dict[tuple[int, torch.dtype, int], tuple[Tensor, str]] = {}
    weight_inputs: dict[str, list[str]] = {}
    weight_dtypes: dict[str, list[list[str]]] = {}
    backend_quantizes = cfg.quantize is not None and cfg.quantize not in recipe.quantizations
    if cfg.weights_as_inputs and backend_quantizes:
        raise ValueError(
            f"--weights_as_inputs cannot be combined with --quantize={cfg.quantize} for the "
            f"{cast(PreTrainedConfig, cfg.policy).type} policy: the backend quantizes a part into modules that "
            "keep their weights to themselves."
        )
    for part in recipe.parts():
        logger.info("Tracing %s", part.name)
        if cfg.weights_as_inputs or part.input_weight_modules is not None:
            part, part_weights = _weights_as_inputs(part, cfg.backend.device, weight_names)
            if part_weights and backend_quantizes:
                raise ValueError(
                    f"The part {part.name} takes weights as inputs, as its recipe chooses, which cannot be "
                    f"combined with --quantize={cfg.quantize} for the {cast(PreTrainedConfig, cfg.policy).type} "
                    "policy: the backend quantizes a part into modules that keep their weights to themselves."
                )
            weights.update(part_weights)
            weight_inputs[part.name] = list(part_weights)
            first = len(part.example_inputs) - len(part_weights)
            weight_dtypes[part.name] = [
                [name, str(weight.dtype).removeprefix("torch.")]
                for name, weight in zip(part_weights, part.example_inputs[first:], strict=True)
            ]
        # Non-strict, the default of PyTorch 2.15, on every PyTorch: PyTorch 2.7 traces strictly by
        # default, and its Dynamo cannot run some policies' Python, such as ACT's.
        with torch.no_grad(), _quantized(cfg, part, recipe):
            program = torch.export.export(part.module, part.example_inputs, strict=False)
            # No op is decomposed: this inlines the higher-order ops a save cannot write, such as the
            # flat_apply that Transformers' vmap attention masks trace to.
            program = program.run_decompositions({})
        if weight_inputs.get(part.name):
            program.example_inputs = _without_weight_values(
                program.example_inputs, len(weight_inputs[part.name])
            )
        torch.export.save(program, traced / f"{part.name}.pt2")
        if part.check is not None:
            part.check.save(traced / f"{part.name}.check.safetensors")
            checks.append(part.name)
        if part.compile_options:
            compile_options[part.name] = part.compile_options
        if part.operator_modules:
            operator_modules[part.name] = list(part.operator_modules)
        programs[part.name] = ProgramFiles(f"{part.name}{cfg.backend.file_suffix}")
        runs.append(ProgramRun(part.name, part.name, part.inputs, part.outputs))
        del part, program
    plan = recipe.plan()
    if cfg.max_task_tokens is not None and plan.task_tokens is None:
        raise ValueError(
            "--max_task_tokens applies only to a policy whose bundle takes any task, such as pi0.5."
        )
    # The policies strip a task, so the exported task with other spacing is no other task.
    other_tasks = {task.strip() for task in cfg.known_tasks} - {(recipe.task or "").strip()}
    if other_tasks and plan.task_tokens is None:
        raise ValueError(
            "--known_tasks applies only to a policy whose bundle takes the task, such as pi0.5 or Praxis-1."
        )
    test_case = recipe.test_case()
    runs = runs if plan.runs is None else _reading_weights(plan.runs, weight_inputs)
    first_runs = [_reading_weights(chunk, weight_inputs) for chunk in plan.first_runs]
    if clashes := sorted(set(weights) & set(plan.constants or {})):
        raise ValueError(f"The recipe's constants {clashes} have the names of weights the programs take.")
    constants = {**(plan.constants or {}), **weights}
    # A test case with values carried between chunks, or of the first chunks from a reset, holds the noise of
    # each of its chunks.
    several = plan.carry or plan.first_runs
    chunk_noise = test_case.noise if test_case.noise is None or not several else test_case.noise[0]
    if chunk_noise is not None and cfg.backend.device == "cuda":
        # Drawn where the programs read it, so a chunk uploads only the robot's frame.
        noise = torch.from_numpy(chunk_noise)
        draw = _DrawNoise(tuple(noise.shape), noise.dtype, cfg.backend.device)
        torch.export.save(torch.export.export(draw, ()), traced / f"{NOISE}.pt2")
        programs[NOISE] = ProgramFiles(f"{NOISE}{cfg.backend.file_suffix}")
        draw_run = ProgramRun(NOISE, NOISE, [], [NOISE])
        runs = [draw_run, *runs]
        first_runs = [[draw_run, *chunk] for chunk in first_runs]
    task_tokens, action_tokens = plan.task_tokens, plan.action_tokens
    manifest = BundleManifest(
        backend=cfg.backend.type,
        runtime=cfg.backend.runtime,
        runtime_imports=list(cfg.backend.runtime_imports),
        runtime_options=cfg.backend.runtime_options,
        programs=programs,
        runs=runs,
        first_runs=first_runs,
        task_tokens=None
        if task_tokens is None
        else TaskTokens(task_tokens.prompt_ops, task_tokens.max_tokens),
        action_tokens=None if action_tokens is None else action_tokens.spec,
        noise_shape=None if chunk_noise is None else list(chunk_noise.shape),
        history=plan.history,
        carry={name: None if shape is None else list(shape) for name, shape in plan.carry.items()},
        task=recipe.task,
        action_names=_robot_action_names(getattr(recipe.config, "action_feature_names", None)),
        action_scale=test_case.action_scale.tolist(),
        tolerance=recipe.bundle_tolerance,
        target=cfg.backend.target(),
        runtime_versions=runtime_versions(cfg.backend.runtime_modules),
        exact_runtime_modules=list(cfg.backend.exact_runtime_modules),
    )
    write_bundle(Bundle(folder, manifest), test_case, recipe.config, constants, task_tokens, action_tokens)
    return {
        "folder": str(folder),
        "output_dir": str(output_dir),
        "manifest": manifest.to_dict(),
        "traced": str(traced),
        "checks": checks,
        "compile_options": compile_options,
        "weights": weight_dtypes,
        "operator_modules": operator_modules,
        # A recipe that quantized its own modules traced no operators of the backend's quantization.
        "quantize": None if cfg.quantize in recipe.quantizations else cfg.quantize,
        "backend": {"type": cfg.backend.type, **draccus.encode(cfg.backend)},
        "log_level": cfg.log_level,
    }


class _WeightsAsInputs(nn.Module):
    """`module` taking the weights `names` as its last inputs, in that order, so its program holds only the others."""

    def __init__(self, module: nn.Module, names: list[str]):
        super().__init__()
        # In a tuple, which a module does not register, so torch.export does not also lift the weights it takes.
        self.wrapped, self.names = (module,), names
        persistent = module.state_dict(keep_vars=True).keys()
        tensors = dict(module.named_parameters(remove_duplicate=False))
        # A non-persistent buffer stays the module's own, so the program leaves out one that forward never reads.
        tensors.update(
            (name, buffer)
            for name, buffer in module.named_buffers(remove_duplicate=False)
            if name in persistent
        )
        inputs = {id(tensors[name]): index for index, name in enumerate(names)}
        # Every weight reaches functional_call, the others from here, so torch.export lifts each once: read from the
        # hidden module, they would be constants, one for every read. Each attribute goes under one name only:
        # functional_call restores one it set twice, through a module held under two names, to the traced value.
        buffers: dict[int, str] = {}
        attributes: set[tuple[int, str]] = set()
        self.sources: dict[str, int | str] = {}
        for name, tensor in tensors.items():
            owner, _, attribute = name.rpartition(".")
            key = (id(module.get_submodule(owner)), attribute)
            if key in attributes:
                continue
            attributes.add(key)
            if id(tensor) in inputs:
                self.sources[name] = inputs[id(tensor)]
                continue
            if id(tensor) not in buffers:
                buffers[id(tensor)] = f"kept_{len(buffers)}"
                self.register_buffer(buffers[id(tensor)], tensor)
            self.sources[name] = buffers[id(tensor)]

    def forward(self, *inputs: Tensor) -> Any:
        count = len(inputs) - len(self.names)
        weights = {
            name: inputs[count + source] if isinstance(source, int) else self.get_buffer(source)
            for name, source in self.sources.items()
        }
        return torch.func.functional_call(self.wrapped[0], weights, inputs[:count], tie_weights=False)


def _weights_as_inputs(
    part: Part, device: str, names: dict[tuple[int, torch.dtype, int], tuple[Tensor, str]] | None = None
) -> tuple[Part, dict[str, Tensor]]:
    """`part` taking its weights as inputs, and their values as the bundle stores them, named as those inputs.

    The weights are the parameters and the persistent buffers of the part's `input_weight_modules`, such as the float8
    banks and scales a recipe quantizes its parameters into. Refuses weights of a dtype NumPy lacks, such as bfloat16,
    for a backend that runs off CUDA: a bundle stores them as their bits, which only a CUDA runtime uploads in their
    dtype.

    `names` holds the name of each weight an earlier part took, by the weight's id, dtype and memory: a weight of a
    module several parts hold keeps the first part's name, so the bundle stores and uploads it once, unless a recipe
    converted it in between.
    """
    names = {} if names is None else names
    modules = part.input_weight_modules
    submodules = dict(part.module.named_modules(remove_duplicate=False))
    unknown = [module for module in modules or () if not module or module not in submodules]
    if unknown:
        raise ValueError(
            f"The part {part.name} has no submodules {unknown}, which its input_weight_modules name."
        )
    persistent = part.module.state_dict(keep_vars=True).keys()
    parameters: dict[str, Tensor] = {}
    taken: set[int] = set()
    # Every name of a tied weight or of an aliased module's weight, so that the modules chosen take it under theirs.
    for name, weight in (
        *part.module.named_parameters(remove_duplicate=False),
        *part.module.named_buffers(remove_duplicate=False),
    ):
        if (
            name in persistent
            and id(weight) not in taken
            and (modules is None or any(name.startswith(f"{module}.") for module in modules))
        ):
            parameters[name] = weight
            taken.add(id(weight))
    if not parameters:
        return part, {}
    if device != "cuda" and any(weight.dtype in _BITS for weight in parameters.values()):
        raise ValueError(
            f"The part {part.name} has weights of a dtype NumPy lacks, such as bfloat16, which only a bundle on CUDA "
            "can take as inputs. Export it without --weights_as_inputs."
        )
    # Kept with its name, so that no other tensor takes the weight's id while the export runs.
    input_names = [
        names.setdefault((id(weight), weight.dtype, weight.data_ptr()), (weight, f"{part.name}.{name}"))[1]
        for name, weight in parameters.items()
    ]
    values = tuple(weight.detach() for weight in parameters.values())
    # The check keeps the part's other inputs: its step reads the weights from the bundle's constants, so they are
    # not on the disk twice.
    part = replace(
        part,
        module=_WeightsAsInputs(part.module, list(parameters)),
        example_inputs=(*part.example_inputs, *values),
        inputs=[*part.inputs, *input_names],
    )
    return part, {name: _stored(value) for name, value in zip(input_names, values, strict=True)}


# The dtypes NumPy, which reads the bundle, lacks, and the unsigned integers of their width that a bundle keeps their
# bits in. A bundle's runtime uploads the bits in the dtype of the input that reads them.
_BITS = {
    torch.bfloat16: torch.uint16,
    torch.float8_e4m3fn: torch.uint8,
    torch.float8_e5m2: torch.uint8,
}


def _stored(value: Tensor) -> Tensor:
    """`value` as a bundle stores it, a value of a dtype NumPy lacks as its bits."""
    return value.view(_BITS[value.dtype]) if value.dtype in _BITS else value


def _without_weight_values(
    example_inputs: tuple[tuple[Any, ...], dict[str, Any]], count: int
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """`example_inputs` with the last `count`, the weights, as zeros that take no memory.

    torch.export.save writes a program's example inputs through host memory all at once, which for a policy's weights
    is twice their size. The bundle's constants hold their values, and the compiler reads only their shapes and dtypes.
    """
    args, kwargs = example_inputs
    zeros = [
        torch.zeros((), dtype=weight.dtype, device=weight.device).expand(weight.shape)
        for weight in args[-count:]
    ]
    return (*args[:-count], *zeros), kwargs


def _reading_weights(runs: list[ProgramRun], weight_inputs: dict[str, list[str]]) -> list[ProgramRun]:
    """`runs`, each reading the weights its program takes as inputs after its other inputs."""
    return [
        replace(run, inputs=[*run.inputs, *weight_inputs[run.program]])
        if run.program in weight_inputs
        else run
        for run in runs
    ]


def _quantized(cfg: ExportConfig, part: Part, recipe: ExportRecipe) -> contextlib.AbstractContextManager:
    """Quantize `part` as `--quantize` asks, unless the recipe did, and return the context to trace it in."""
    if cfg.quantize is None or cfg.quantize in recipe.quantizations:
        return contextlib.nullcontext()
    if part.check is not None:
        raise ValueError(
            f"The {cast(PreTrainedConfig, cfg.policy).type} policy checks its {part.name} program to within what "
            "rounding moves it, which a quantized program cannot meet. Export it without --quantize."
        )
    return cfg.backend.quantized(part.module, part.example_inputs, cfg.quantize)


def compile_step(request: dict[str, Any]) -> dict[str, Any]:
    """Compile the saved program `request["program"]` with `request["backend"]` into `request["path"]`.

    Removes the saved program once it is loaded, since nothing reads it again.

    Returns the name of the data file the backend wrote beside it, if any.
    """
    for plugin in request["plugins"]:
        parser.load_plugin(plugin)
    for module in request.get("operator_modules", []):
        importlib.import_module(module)
    backend = draccus.decode(ExportBackendConfig, request["backend"])
    path = Path(request["path"])
    quantize = request.get("quantize")
    if module := backend.quantizations.get(quantize):
        try:
            importlib.import_module(module)
        except ImportError as error:
            raise ImportError(
                f"A part traced with --quantize={quantize} holds operators that {module} registers, and it does "
                f"not import: {error}"
            ) from error
    try:
        # Lowering needs no autograd, and some of ExecuTorch's passes fail when it records them (complex views).
        with torch.no_grad():
            # The trace step of this export wrote the program.
            program = _load_traced(Path(request["program"]))
            options = request.get("compile_options")
            data = backend.compile(
                program if backend.bfloat16 else _float32_program(program),
                path,
                **({"compile_options": options} if options else {}),
            )
    except ImportError as error:
        if not backend.packages:
            raise
        raise backend.install_error(error) from error
    return {"data": None if data is None else data.name}


def _load_traced(path: Path) -> torch.export.ExportedProgram:
    """Load the program the trace step saved at `path`, and remove its file.

    The file holds the part's weights, as large as the program the backend writes from it, so removing it first
    keeps the two off the disk at once: the largest part of a large policy needs that much less free disk.
    """
    program = torch.export.load(path)  # nosec B614
    path.unlink()
    return program


def _float32_program(program: torch.export.ExportedProgram) -> torch.export.ExportedProgram:
    """Turn `program` from bfloat16 to float32, since its backend would leave bfloat16 to slow CPU kernels."""
    for tensors in (program.state_dict, program.constants):
        for name, x in tensors.items():
            tensors[name] = _float32(x)
    program.example_inputs = tree_map(_float32, program.example_inputs)
    for module in program.graph_module.modules():
        if isinstance(module, torch.fx.GraphModule):
            for node in module.graph.nodes:
                node.args, node.kwargs = tree_map(_float32, (node.args, node.kwargs))
                node.meta["val"] = tree_map(_float32, node.meta.get("val"))
    program.graph_module.recompile()
    return program


def _float32(x: Any) -> Any:
    """A bfloat16 tensor, or the dtype itself, in float32, and anything else as it is."""
    if isinstance(x, Tensor) and x.dtype == torch.bfloat16:
        return nn.Parameter(x.float(), requires_grad=False) if isinstance(x, nn.Parameter) else x.float()
    return torch.float32 if x is torch.bfloat16 else x


def check_step(request: dict[str, Any]) -> dict[str, Any]:
    """Run the compiled program `request["path"]` on the inputs of its part's check `request["check"]`.

    Refuses the program if its outputs differ from the part's by more than `PROGRAM_FLOOR_FACTOR` times what
    rounding moves them.
    """
    for plugin in request["plugins"]:
        parser.load_plugin(plugin)
    backend = draccus.decode(ExportBackendConfig, request["backend"])
    path = Path(request["path"])
    check = ProgramCheck.load(Path(request["check"]), backend.device)
    data = None if request["data"] is None else Path(request["data"])
    weights = []
    if request.get("weights"):
        # A part that takes its weights as inputs reads them from the bundle's constants, as the bundle stores them.
        with safe_open(request["constants"], framework="pt", device=backend.device) as file:
            for name, dtype in request["weights"]:
                weights.append(file.get_tensor(name).view(getattr(torch, dtype)))
    inputs = check.inputs if backend.bfloat16 else map(_float32, check.inputs)
    outputs = backend.run(path, data, (*inputs, *weights))
    if failures := check.failures(path.stem, outputs):
        raise RuntimeError(
            f"The compiled {path.stem} program computes something else than PyTorch on its own inputs, by more "
            f"than {PROGRAM_FLOOR_FACTOR:g} times what rounding moves it: {'; '.join(failures)}."
        )
    return {}


STEPS = {"trace": trace_step, "compile": compile_step, "check": check_step}


def main() -> None:
    """Run the step `sys.argv[1]` names and write its result."""
    request = json.loads(Path(sys.argv[1]).read_text())
    # The trace step learns the level from the command line it parses.
    set_log_level(request.get("log_level", "INFO"))
    register_third_party_plugins(kinds=("policy", "backend"))
    # The test case is the policy's float32 arithmetic, which a bundle is checked against with TF32 programs or
    # without. TF32, which PyTorch uses for cuDNN convolutions by default, moves a float32 policy's actions by about
    # 1e-3 of their spread, in the test case and in kernels a compiler builds from PyTorch's.
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    result = STEPS[request["step"]](request)
    Path(request["result"]).write_text(json.dumps(result))


if __name__ == "__main__":
    main()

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

from types import SimpleNamespace


def export_config(task: str = "", device: str = "cpu", **fields) -> SimpleNamespace:
    """What `lerobot-export` hands a recipe, for a recipe built in the test's process."""
    fields = {"known_tasks": [], "max_task_tokens": None, "quantize": None, **fields}
    backend = SimpleNamespace(device=device, tf32=False)
    return SimpleNamespace(backend=backend, seed=0, dataset=None, task=task, tolerance=None, **fields)

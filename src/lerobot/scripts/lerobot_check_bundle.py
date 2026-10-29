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

"""Check a bundle on this machine: `lerobot-check-bundle <bundle folder>`.

It loads the programs and replays the test case as `lerobot-rollout` does before the robot moves, and exits
with an error if the actions differ by more than the bundle's tolerance. Like every installed command, it does
not look for modules in the current folder, so a .py file shipped with a bundle does not load even when the
command starts inside the bundle's folder, unless PYTHONPATH names that folder, as an empty entry does.
"""

import sys

from lerobot.bundle import Bundle, BundleEngine, is_bundle
from lerobot.utils import init_logging

USAGE = "usage: lerobot-check-bundle <bundle folder>"


def main() -> None:
    """Entry point of `lerobot-check-bundle`."""
    if sys.argv[1:] in (["-h"], ["--help"]):
        print(USAGE)
        return
    if len(sys.argv) != 2:
        sys.exit(USAGE)
    if not is_bundle(sys.argv[1]):
        sys.exit(f"error: {sys.argv[1]} is not a bundle: it has no export.json.")
    init_logging()
    BundleEngine(Bundle.read(sys.argv[1]))


if __name__ == "__main__":
    main()

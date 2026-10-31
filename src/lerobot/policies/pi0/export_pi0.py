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

"""Export pi0 as one program, as the default recipe does."""

from lerobot.export import BFLOAT16_STEPS_TOLERANCE, ActionChunkRecipe


class PI0ExportRecipe(ActionChunkRecipe):
    """[`ActionChunkRecipe`], held in bfloat16 to the tolerance of pi0's ten denoising steps."""

    bfloat16_tolerance = BFLOAT16_STEPS_TOLERANCE

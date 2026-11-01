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
"""The attention of the video VAE."""

from functools import partial

import torch

from lerobot.policies.flux3.f3 import video_vae
from lerobot.policies.flux3.f3.video_vae import Natten3D


def test_natten_kernels_get_the_window_and_the_backend(monkeypatch):
    calls = []

    def kernel(name, q, k, v, *, kernel_size, backend, is_causal=None):  # stands in for na2d and na3d
        calls.append((name, q.shape[1:-2], kernel_size, is_causal, backend))
        return v

    for name in ("na2d", "na3d"):
        monkeypatch.setattr(video_vae, name, partial(kernel, name), raising=False)
    # One block runs every call, so none can keep the backend of an earlier one.
    block = Natten3D(16, [3, 5, 3], 2)
    video = torch.randn(1, 4, 6, 6, 16)
    monkeypatch.delenv("F3_NATTEN_BACKEND", raising=False)
    block(video)
    monkeypatch.setenv("F3_NATTEN_BACKEND", "no-such-backend")  # NATTEN checks the name, not the VAE
    block(video)
    block(video[:, :1])
    monkeypatch.delenv("F3_NATTEN_BACKEND")
    block(video[:, :1])
    assert calls == [
        ("na3d", (4, 6, 6), [3, 5, 3], [True, False, False], None),
        ("na3d", (4, 6, 6), [3, 5, 3], [True, False, False], "no-such-backend"),
        ("na2d", (6, 6), [5, 3], None, "no-such-backend"),
        ("na2d", (6, 6), [5, 3], None, None),
    ]

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Hugging Face components the released checkpoints load besides their own weights.

Each is pinned to the Hub commit the checkpoints were validated with and downloads into the
Hugging Face cache on first use (set ``HF_HOME`` to move the cache, ``HF_HUB_OFFLINE=1`` to
run from it without network access).
"""

from __future__ import annotations

# The VAE the checkpoints decode with, used when no VAE file sits next to their config.json.
VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"
VAE_FILENAME = "Wan2.2_VAE.pth"
VAE_REVISION = "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"

# Hub commits of the text tokenizers the checkpoint configs name.
TOKENIZER_REVISIONS = {
    "Qwen/Qwen3-VL-8B-Instruct": "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b",
}

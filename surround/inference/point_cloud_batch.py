# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Pack a point-cloud inference request into a Cosmos batch with the training layout."""

from __future__ import annotations

from typing import Any

import torch
from surround.datasets.point_cloud_sample import (
    CAPTION_KEY,
    pack_point_cloud_sample,
    POINT_CLOUD_COVERAGE_KEY,
    POINT_CLOUD_RENDER_KEY,
    target_caption,
)


def build_point_cloud_batch(
    *,
    views: list[torch.Tensor],
    render: torch.Tensor,
    prompt: str,
    negative_prompt: str | None,
    fps: int,
    conditioning_fps: float,
    device: str | int,
) -> dict[str, Any]:
    """Pack a point-cloud request with ``pack_point_cloud_sample``, the layout training uses.

    ``fps`` is the caption's whole frame rate; ``conditioning_fps`` is the render's exact rate.
    """
    assert render.dtype == torch.uint8 and render.shape[0] == 3, (
        render.dtype,
        render.shape,
    )
    data = pack_point_cloud_sample(
        {CAPTION_KEY: target_caption(prompt, fps)},
        views=views,
        target=torch.zeros_like(render),
        render=render,
    )
    batch: dict[str, Any] = {
        "video": [data["video"]],
        "mode": ["image2video"],
        "prompt": [prompt],
        CAPTION_KEY: [data[CAPTION_KEY]],
        "conditioning_fps": [torch.tensor(conditioning_fps, dtype=torch.float32)],
        "image_size": [
            size.unsqueeze(0).to(device=device) for size in data["image_size"]
        ],
        "sequence_plan": [data["sequence_plan"]],
        POINT_CLOUD_RENDER_KEY: [data[POINT_CLOUD_RENDER_KEY].unsqueeze(0)],
        POINT_CLOUD_COVERAGE_KEY: [data[POINT_CLOUD_COVERAGE_KEY].unsqueeze(0)],
    }
    if negative_prompt is not None:
        batch[f"neg_{CAPTION_KEY}"] = [negative_prompt]
    return batch

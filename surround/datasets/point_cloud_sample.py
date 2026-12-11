# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""The sample layout that point-cloud training and inference share.

A sample packs two to six input images as clean image items, followed by the fully generated target
clip. The point cloud built from the input images, rendered along the clip's camera path in the
target's projection (black wherever no point lands), reaches the model under
``POINT_CLOUD_RENDER_KEY``, and the fraction of each target token it covers under
``POINT_CLOUD_COVERAGE_KEY``. Nothing here depends on the projection: the render sets the
canvas, and the target is generated in the render's projection and aspect ratio.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import av
import numpy as np
import torch
from cosmos_framework.data.generator.sequence_packing import SequencePlan
from PIL import Image
from surround.datasets.published_caption import PublishedCaptionResolutionFormatter

CAPTION_KEY = "ai_caption"
POINT_CLOUD_RENDER_KEY = "point_cloud_render"
POINT_CLOUD_COVERAGE_KEY = "point_cloud_coverage"
# Input images are shown at native size next to a target at least this many pixels high, and scaled
# down with a shorter target. This is how the released models were trained.
VIEW_REFERENCE_HEIGHT = 960
# One Surround token covers 16x VAE downsampling times a 2x2 patch, and four frames in time.
TOKEN_PIXELS = 32
TOKEN_FRAMES = 4
# Renders are lossy video; a pixel counts as covered when any channel clears this level.
COVERED_PIXEL_THRESHOLD = 16
# Output pixels of wrap-around context on each side of the seam in ``resize_circular``.
CIRCULAR_PAD_PIXELS = 8
# A fixed description of an equirectangular target, appended to every caption the models were
# trained with.
ERP_VIDEO_PROMPT = (
    "True 2:1 equirectangular projection, proper zenith/nadir pole geometry, "
    "seamless 360° horizontal wrap. "
    "All static geometry remains permanently static: buildings, terrain, walls, floors, "
    "ceilings, roads, vegetation trunks, rocks, and all man-made structures "
    "maintain absolute pixel-locked positions across every frame. "
    "Zero structural deformation, zero background warping, zero surface drift. "
    "Flawless inter-frame coherence."
)


def append_erp_prompt(caption: str) -> str:
    """``caption`` followed by ``ERP_VIDEO_PROMPT``, joined as in training.

    A caption that already ends with it is returned as is, so a prompt written with it is
    not given it twice.
    """
    caption = caption.strip()
    if caption.endswith(ERP_VIDEO_PROMPT):
        return caption
    if not caption:
        return ERP_VIDEO_PROMPT
    return f"{caption}{'' if caption.endswith('.') else '.'} {ERP_VIDEO_PROMPT}"


def target_caption(prompt: str, fps: int) -> str:
    """Native structured caption for a target clip; the empty string is uncaptioned."""
    text = prompt.strip()
    if not text:
        return ""
    return json.dumps({"temporal_caption": text, "fps": fps}, ensure_ascii=False)


def format_target_prompt(caption: str, target_size: torch.Tensor) -> str:
    """Model-input text for a caption on an exact ``[H, W, H, W]`` target canvas."""
    prompt_data: dict[str, Any] = {CAPTION_KEY: caption, "image_size": target_size}
    PublishedCaptionResolutionFormatter(caption_key=CAPTION_KEY)(prompt_data)
    return prompt_data[CAPTION_KEY]


def resize_circular(frame: av.VideoFrame, height: int, width: int) -> np.ndarray:
    """An equirectangular frame as RGB ``[H, W, 3]`` resized across its seam.

    Columns from each edge are copied past the opposite edge, so the bilinear filter sees the
    wrap, and the padding is cropped after resizing. FFmpeg's bilinear scaler resizes, as it does
    for every other decoded clip. It never raises: ``decode_clip`` calls it while decoding.
    """
    source_height, source_width = frame.height, frame.width
    rgb = frame.to_ndarray(format="rgb24")
    if (source_height, source_width) == (height, width):
        return rgb
    source_pad = max(1, round(CIRCULAR_PAD_PIXELS * source_width / width))
    padded = np.concatenate(
        (rgb[:, source_width - source_pad :], rgb, rgb[:, :source_pad]), axis=1
    )
    resized = (
        av.VideoFrame.from_ndarray(padded, format="rgb24")
        .reformat(width=width + 2 * CIRCULAR_PAD_PIXELS, height=height)
        .to_ndarray()
    )
    return resized[:, CIRCULAR_PAD_PIXELS : CIRCULAR_PAD_PIXELS + width]


def _check_canvas(
    path: Path,
    source_hw: tuple[int, int],
    canvas_hw: tuple[int, int],
    *,
    circular_resize: bool,
    refuse_upscaling: bool,
) -> None:
    """Refuse a clip's canvas before decoding: raising mid-decode can hang PyAV's frame
    threads."""
    (source_height, source_width), (height, width) = source_hw, canvas_hw
    if circular_resize and width != 2 * height:
        raise ValueError(
            f"{path} is {source_height}x{source_width}; resizing across the "
            f"equirectangular seam needs a 2:1 canvas, not {height}x{width}"
        )
    if refuse_upscaling and (source_height < height or source_width < width):
        raise ValueError(
            f"{path} is {source_height}x{source_width}; refusing to upscale it to "
            f"{height}x{width}"
        )


def decode_clip(
    path: Path,
    frame_count: int,
    height: int,
    width: int | None = None,
    *,
    circular_resize: bool = False,
    refuse_upscaling: bool = False,
) -> tuple[torch.Tensor, float]:
    """Decode the first ``frame_count`` frames at ``height`` as uint8 ``[3, T, H, W]``.

    ``width`` defaults to the clip's own aspect ratio, rounded to whole tokens. Each frame is
    placed by its presentation timestamp, so a clip with a missing or doubled frame is refused
    instead of drifting out of step with its render. With ``circular_resize``, frames are
    resized across the equirectangular seam (``resize_circular``) onto a canvas that must be
    2:1. With ``refuse_upscaling``, a clip smaller than the canvas is refused.
    """
    with av.open(str(path)) as container:
        if not container.streams.video:
            raise ValueError(f"{path} has no video stream")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = stream.average_rate or stream.guessed_rate
        if rate is None:
            raise ValueError(f"{path} has no frame rate")
        fps = float(rate)
        source = stream.codec_context
        if width is None:
            width = (
                round(height * source.width / source.height / TOKEN_PIXELS)
                * TOKEN_PIXELS
            )
        _check_canvas(
            path,
            (source.height, source.width),
            (height, width),
            circular_resize=circular_resize,
            refuse_upscaling=refuse_upscaling,
        )
        video = np.empty((3, frame_count, height, width), dtype=np.uint8)
        decoded = np.zeros(frame_count, dtype=bool)
        doubled = []
        # A frame can be smaller than the stream's header says; like a doubled frame, it is
        # refused after the loop.
        undersized = []
        first_pts = stream.start_time or 0
        # Read to the end of the stream: stopping a frame-threaded decoder midway can hang.
        # A frame without a timestamp cannot be placed; it is reported as missing below.
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            index = round(float((frame.pts - first_pts) * stream.time_base) * fps)
            if 0 <= index < frame_count:
                if decoded[index]:
                    doubled.append(index)
                if refuse_upscaling and (frame.height < height or frame.width < width):
                    undersized.append(index)
                    continue
                rgb = (
                    resize_circular(frame, height, width)
                    if circular_resize
                    else frame.reformat(
                        width=width, height=height, format="rgb24"
                    ).to_ndarray()
                )
                video[:, index] = rgb.transpose(2, 0, 1)
                decoded[index] = True
    if undersized:
        raise ValueError(
            f"{path} has frames {undersized[:5]} smaller than {height}x{width}; refusing to "
            "upscale them"
        )
    if doubled:
        raise ValueError(f"{path} has more than one frame at {doubled[:5]}")
    if not decoded.all():
        missing = np.flatnonzero(~decoded).tolist()
        raise ValueError(
            f"{path} lacks frames {missing[:5]} of its first {frame_count}"
        )
    return torch.from_numpy(video), fps


def view_canvas(view_size: tuple[int, int], target_height: int) -> tuple[int, int]:
    """``(height, width)`` of a ``(width, height)`` input image shown with a target ``target_height``
    pixels high, rounded up to whole tokens. Input images are never enlarged past native size."""
    width, height = view_size
    scale = min(1.0, target_height / VIEW_REFERENCE_HEIGHT)
    scaled_height = math.ceil(height * scale / TOKEN_PIXELS) * TOKEN_PIXELS
    scaled_width = math.ceil(width * scale / TOKEN_PIXELS) * TOKEN_PIXELS
    return scaled_height, scaled_width


def load_view(path: Path, size_hw: tuple[int, int]) -> torch.Tensor:
    """Read one input image as a one-frame uint8 video ``[3, 1, H, W]``."""
    height, width = size_hw
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).unsqueeze(1).contiguous()


def render_coverage(render: torch.Tensor) -> torch.Tensor:
    """Fraction of covered render pixels under each target token: ``[T_latent, H/32, W/32]``.

    The first latent covers frame 0 alone; every later latent covers the next four frames,
    matching the causal VAE.
    """
    channels, frames, height, width = render.shape
    assert channels == 3 and (frames - 1) % TOKEN_FRAMES == 0, render.shape
    assert height % TOKEN_PIXELS == 0 and width % TOKEN_PIXELS == 0, render.shape
    covered = render.amax(dim=0) > COVERED_PIXEL_THRESHOLD
    blocks = covered.reshape(
        frames,
        height // TOKEN_PIXELS,
        TOKEN_PIXELS,
        width // TOKEN_PIXELS,
        TOKEN_PIXELS,
    )
    spatial = blocks.sum(dim=(2, 4), dtype=torch.int16) / TOKEN_PIXELS**2
    rest = spatial[1:].reshape(-1, TOKEN_FRAMES, *spatial.shape[1:]).mean(dim=1)
    return torch.cat((spatial[:1], rest), dim=0)


def point_cloud_sequence_plan() -> SequencePlan:
    """Input images are clean context items; the final item, the target clip, is generated in full."""
    return SequencePlan(
        has_text=True,
        has_vision=True,
        condition_frame_indexes_vision=[],
        group_vision_items_for_loss=True,
        has_action=False,
    )


def pack_point_cloud_sample(
    data: dict[str, Any],
    *,
    views: list[torch.Tensor],
    target: torch.Tensor,
    render: torch.Tensor,
) -> dict[str, Any]:
    """Pack input images, target, render, and coverage the way training and inference both do."""
    _, _, height, width = target.shape
    target_size = torch.tensor([height, width, height, width], dtype=torch.float)
    view_sizes = [
        torch.tensor([*view.shape[-2:], *view.shape[-2:]], dtype=torch.float)
        for view in views
    ]
    data["video"] = [*views, target]
    data["image_size"] = [*view_sizes, target_size]
    # Cosmos picks each sample's training noise shift from this size, not the first input image's.
    data["target_image_size"] = target_size
    data[POINT_CLOUD_RENDER_KEY] = render
    data[POINT_CLOUD_COVERAGE_KEY] = render_coverage(render)
    data["sequence_plan"] = point_cloud_sequence_plan()
    data[CAPTION_KEY] = format_target_prompt(data[CAPTION_KEY], target_size)
    return data

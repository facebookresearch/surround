# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Circular latent encoding of equirectangular clips.

A plain VAE pass zero-pads both edges of an ERP, so the columns either side of its seam are
encoded and decoded without each other. Circular encoding instead wraps an eighth of the width from the
opposite edge onto each side, runs the VAE on the widened clip and crops the extra columns off its
output, which keeps the ordinary shape. The eighth is rounded up to whole latent columns, so
every canvas wraps cleanly: 15 at 960, 20 at 1280, 8 at 480 and 23 at 1440.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch

CIRCULAR_PAD_DIVISOR = 8


def wrapped_latent_columns(latent_width: int) -> int:
    """Latent columns wrapped onto each side: an eighth of the width, rounded up."""
    return math.ceil(latent_width / CIRCULAR_PAD_DIVISOR)


def _wrap(x: torch.Tensor, pad: int) -> torch.Tensor:
    return torch.cat((x[..., -pad:], x, x[..., :pad]), dim=-1)


def encode_circular(
    encode: Callable[[torch.Tensor], torch.Tensor],
    video: torch.Tensor,
    spatial_compression: int,
) -> torch.Tensor:
    """Encode ``[..., W]`` ERP pixels with ``wrapped_latent_columns`` wrapped onto each side."""
    width = video.shape[-1]
    if width % spatial_compression:
        raise ValueError(
            f"circular encoding needs an ERP width that is a multiple of "
            f"{spatial_compression}, got {width}"
        )
    latent_width = width // spatial_compression
    latent_pad = wrapped_latent_columns(latent_width)
    latent = encode(_wrap(video, latent_pad * spatial_compression))
    return latent[..., latent_pad : latent_pad + latent_width]


def decode_circular(
    decode: Callable[[torch.Tensor], torch.Tensor],
    latent: torch.Tensor,
    spatial_compression: int,
) -> torch.Tensor:
    """Decode ``[..., W]`` ERP latents with ``wrapped_latent_columns`` wrapped onto each side."""
    width = latent.shape[-1]
    latent_pad = wrapped_latent_columns(width)
    pad = latent_pad * spatial_compression
    video = decode(_wrap(latent, latent_pad))
    return video[..., pad : pad + width * spatial_compression]

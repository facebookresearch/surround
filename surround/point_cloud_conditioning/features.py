# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Per-token features of a point-cloud render, kept free of model imports for CPU tests.

A generated token's feature is the render's VAE latent under that token (one ``p x p`` patch of
every latent channel) plus the fraction of the token's pixels the render covers. Clean context
items (the input images) carry no render and count as fully covered.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch
from surround.datasets.point_cloud_sample import (
    POINT_CLOUD_COVERAGE_KEY,
    POINT_CLOUD_RENDER_KEY,
)


def render_feature_dim(latent_channels: int, patch_size: int) -> int:
    """Patchified render latent plus one coverage channel."""
    return latent_channels * patch_size * patch_size + 1


def patchify_latent(latent: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Group a latent ``[C, T, H, W]`` into token features ``[T, H/p, W/p, C*p*p]``."""
    assert latent.ndim == 4, latent.shape
    tokens = torch.nn.functional.pixel_unshuffle(latent.transpose(0, 1), patch_size)
    return tokens.permute(0, 2, 3, 1)


def render_patch_features(
    latent: torch.Tensor, patch_size: int, coverage: torch.Tensor
) -> torch.Tensor:
    """Token features ``[T, H/p, W/p, C*p*p + 1]``: the render latent plus its coverage.

    ``coverage`` gives each token's covered fraction ``[T, H/p, W/p]``.
    """
    patches = patchify_latent(latent, patch_size)
    if coverage.shape != patches.shape[:3]:
        raise ValueError(
            f"render coverage {tuple(coverage.shape)} does not match tokens "
            f"{tuple(patches.shape[:3])}"
        )
    return torch.cat((patches, coverage.to(patches).unsqueeze(-1)), dim=-1)


def context_item_features(latent: torch.Tensor, patch_size: int) -> torch.Tensor:
    """A clean context item (an input image) carries no render and is fully covered."""
    channels, frames, height, width = latent.shape[-4:]
    features = latent.new_zeros(
        (
            frames,
            height // patch_size,
            width // patch_size,
            render_feature_dim(channels, patch_size),
        )
    )
    features[..., -1] = 1
    return features


def point_cloud_token_features(
    *,
    data_batch: Mapping[str, Any],
    x0_tokens_vision: list[torch.Tensor],
    num_vision_items_per_sample: list[int] | None,
    encode: Callable[[torch.Tensor], torch.Tensor],
    patch_size: int,
    tensor_kwargs: Mapping[str, Any],
) -> list[torch.Tensor]:
    """Return one token-feature grid per vision item, in the flat item order.

    Each sample's last item is its generated target and receives the encoded uint8 render with
    the sample's coverage; earlier items are clean context input images.
    """
    renders = data_batch.get(POINT_CLOUD_RENDER_KEY)
    coverages = data_batch.get(POINT_CLOUD_COVERAGE_KEY)
    item_counts = (
        [1] * len(x0_tokens_vision)
        if num_vision_items_per_sample is None
        else list(num_vision_items_per_sample)
    )
    if (
        renders is None
        or coverages is None
        or len(renders) != len(item_counts)
        or len(coverages) != len(item_counts)
        or any(count < 1 for count in item_counts)
        or sum(item_counts) != len(x0_tokens_vision)
    ):
        raise ValueError(
            f"point-cloud conditioning needs one {POINT_CLOUD_RENDER_KEY} and one "
            f"{POINT_CLOUD_COVERAGE_KEY} per sample"
        )
    features: list[torch.Tensor] = []
    offset = 0
    for count, render, coverage in zip(item_counts, renders, coverages, strict=True):
        features.extend(
            context_item_features(x0_tokens_vision[offset + item], patch_size)
            for item in range(count - 1)
        )
        target_latent = x0_tokens_vision[offset + count - 1]
        video = render if render.ndim == 5 else render.unsqueeze(0)
        assert video.dtype == torch.uint8 and video.shape[0] == 1, (
            video.dtype,
            video.shape,
        )
        with torch.no_grad():
            latent = encode(video.to(**tensor_kwargs).div_(127.5).sub_(1.0))
            latent = latent.float()[0]
        if latent.shape != target_latent.shape[-4:]:
            raise ValueError(
                f"render latent {tuple(latent.shape)} does not match target latent "
                f"{tuple(target_latent.shape)}"
            )
        features.append(
            render_patch_features(
                latent, patch_size, coverage.reshape(coverage.shape[-3:])
            )
        )
        offset += count
    return features

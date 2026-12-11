# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Pure inference-state helpers for control classifier-free guidance."""

from __future__ import annotations

import math
from dataclasses import replace

import torch

from cosmos_framework.data.generator.sequence_packing import SequencePlan
from cosmos_framework.model.generator.utils.data_and_condition import GenerationDataClean


def build_no_control_inference_state(
    sequence_plans: list[SequencePlan],
    gen_data_clean: GenerationDataClean,
) -> tuple[list[SequencePlan], GenerationDataClean, list[int]] | None:
    """Drop all but each sample's target vision item for control-CFG."""
    num_items_per_sample = gen_data_clean.num_vision_items_per_sample
    if num_items_per_sample is None or all(n <= 1 for n in num_items_per_sample):
        return None

    assert gen_data_clean.x0_tokens_vision is not None

    new_x0_tokens_vision: list[torch.Tensor] = []
    new_raw_state_vision: list[torch.Tensor] | None = (
        [] if gen_data_clean.raw_state_vision is not None else None
    )
    new_vision_patch_features: list[torch.Tensor] | None = (
        [] if gen_data_clean.vision_patch_features is not None else None
    )
    new_temporal_positions_vision: list[torch.Tensor] | None = (
        [] if gen_data_clean.temporal_positions_vision is not None else None
    )
    ctrl_dims_per_sample: list[int] = []
    vis_offset = 0
    for n_vis in num_items_per_sample:
        ctrl_dim_i = 0
        for item_index in range(n_vis - 1):
            shape = gen_data_clean.x0_tokens_vision[vis_offset + item_index].shape
            ctrl_dim_i += math.prod(shape)
        ctrl_dims_per_sample.append(ctrl_dim_i)
        target_index = vis_offset + n_vis - 1
        new_x0_tokens_vision.append(gen_data_clean.x0_tokens_vision[target_index])
        if new_raw_state_vision is not None:
            assert gen_data_clean.raw_state_vision is not None
            new_raw_state_vision.append(gen_data_clean.raw_state_vision[target_index])
        if new_vision_patch_features is not None:
            assert gen_data_clean.vision_patch_features is not None
            new_vision_patch_features.append(
                gen_data_clean.vision_patch_features[target_index]
            )
        if new_temporal_positions_vision is not None:
            assert gen_data_clean.temporal_positions_vision is not None
            new_temporal_positions_vision.append(
                gen_data_clean.temporal_positions_vision[target_index]
            )
        vis_offset += n_vis

    target_only = GenerationDataClean(
        batch_size=gen_data_clean.batch_size,
        is_image_batch=gen_data_clean.is_image_batch,
        raw_state_vision=new_raw_state_vision,
        x0_tokens_vision=new_x0_tokens_vision,
        vision_patch_features=new_vision_patch_features,
        temporal_positions_vision=new_temporal_positions_vision,
        fps_vision=gen_data_clean.fps_vision,
        num_vision_items_per_sample=None,
        raw_state_action=gen_data_clean.raw_state_action,
        x0_tokens_action=gen_data_clean.x0_tokens_action,
        action_domain_id=gen_data_clean.action_domain_id,
        fps_action=gen_data_clean.fps_action,
        raw_action_dim=gen_data_clean.raw_action_dim,
        raw_state_sound=gen_data_clean.raw_state_sound,
        x0_tokens_sound=gen_data_clean.x0_tokens_sound,
        fps_sound=gen_data_clean.fps_sound,
    )

    # Preserve fields added to SequencePlan unless target-only packing must
    # intentionally change them. In particular, per-item mRoPE reset remains
    # active for the target branch.
    target_plans = [
        replace(plan, share_vision_temporal_positions=False)
        for plan in sequence_plans
    ]
    return target_plans, target_only, ctrl_dims_per_sample

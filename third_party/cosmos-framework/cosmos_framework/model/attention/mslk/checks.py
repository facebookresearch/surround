# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

MSLK backend checks
"""

from functools import partial

import torch

from cosmos_framework.model.attention.checks import attention_param_checks, attention_tensor_checks
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.mslk import MSLK_SUPPORTED
from cosmos_framework.model.attention.mslk.meta import (
    get_bwd_dtypes,
    get_fwd_dtypes,
    MSLK_HEAD_DIMS,
    MSLK_MIN_BACKWARD_QUERY_TOKENS,
)
from cosmos_framework.model.attention.utils import get_arch_tag, log_or_raise_error


def mslk_attention_check(
    query_shape: torch.Size,
    key_shape: torch.Size,
    value_shape: torch.Size,
    dtype: torch.dtype,
    device: torch.device,
    requires_grad: bool,
    is_causal: bool,
    causal_type: CausalType,
    is_varlen: bool,
    deterministic: bool = False,
    raise_error: bool = False,
) -> bool:
    """
    Input validation function for the MSLK (CUTLASS Blackwell FMHA) backend.

    Parameters:
        query_shape (torch.Size): Shape of 4-D query tensor (`[batch, seqlen, heads, head_dim]`).

        key_shape (torch.Size): Shape of 4-D key tensor (`[batch, seqlen_kv, heads_kv, head_dim]`).

        value_shape (torch.Size): Shape of 4-D value tensor (`[batch, seqlen_kv, heads_kv, head_dim_v]`).

        dtype (torch.dtype): Data type of tensors.

        device (torch.device): Device of tensors.

        requires_grad (bool): Whether tensors require gradients (training vs inference).

        is_causal (bool): whether or not causal masking is enabled.

        causal_type (CausalType): causal masking mode. Choices: `CausalType.TopLeft`,
            `CausalType.BottomRight`, `CausalType.DontCare`. Required when `is_causal = True`.

        is_varlen (bool): whether or not a variable length (varlen) use case. Must be inferred
            beforehand based on arguments such as seqlens_{Q,KV} or cumulative_seqlen_{Q,KV} being
            passed.

        deterministic (bool): Deterministic backward pass required, including through PyTorch's global
            deterministic mode: the MSLK kernels follow neither, so callers fold that mode into this flag.

        raise_error (bool): whether to raise an error if any checks fail or no backend is selected,
            instead of just returning False. Default is False.

    Returns:
        success (bool): whether use case is compatible with the MSLK backend.

    Varlen causal masking aligns every packed sequence independently, which assumes each sequence has at
    least as many keys as queries. Cosmos only packs causal self-attention, where the two lengths are equal.
    """
    target_fn = partial(log_or_raise_error, raise_error=raise_error)

    if not MSLK_SUPPORTED:
        target_fn(
            "MSLK Attention is not supported in this environment. Run with debug logs to find out why, or choose "
            "another backend.",
            exception=RuntimeError,
        )
        return False

    arch_tag = get_arch_tag(device)
    if not attention_tensor_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        dtype=dtype,
        requires_grad=requires_grad,
        supported_dtypes_forward=get_fwd_dtypes(arch_tag),
        supported_dtypes_backward=get_bwd_dtypes(arch_tag),
        supports_mla=False,
        # The kernels group query heads over shared KV heads natively (head h reads KV head h // (H_Q // H_KV)).
        supports_gqa_mqa=True,
        raise_error=raise_error,
        backend_name="MSLK",
    ):
        target_fn("MSLK Attention does not support the given inputs.", exception=RuntimeError)
        return False

    head_dim = query_shape[-1]
    if head_dim not in MSLK_HEAD_DIMS:
        target_fn(f"MSLK Attention supports head dims {MSLK_HEAD_DIMS}, got {head_dim=}.", exception=ValueError)
        return False

    seqlen_q, seqlen_kv = query_shape[1], key_shape[1]
    if seqlen_q == 0 or seqlen_kv == 0:
        target_fn(
            f"MSLK Attention does not support empty query or key/value sequences, got {seqlen_q=}, {seqlen_kv=}.",
            exception=ValueError,
        )
        return False

    if seqlen_q > seqlen_kv:
        target_fn(
            f"MSLK Attention requires seqlen_q <= seqlen_kv, got {seqlen_q=}, {seqlen_kv=}.",
            exception=ValueError,
        )
        return False

    if requires_grad and seqlen_q < MSLK_MIN_BACKWARD_QUERY_TOKENS:
        target_fn(
            f"MSLK Attention backward requires at least {MSLK_MIN_BACKWARD_QUERY_TOKENS} query tokens, got "
            f"{seqlen_q=}.",
            exception=ValueError,
        )
        return False

    if deterministic:
        target_fn("MSLK Attention does not provide a deterministic backward pass here.", exception=ValueError)
        return False

    # Verifies causal_type is a CausalType instance when is_causal
    # Verifies DontCare is not used unless seqlen_q == seqlen_kv
    attention_param_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        is_causal=is_causal,
        causal_type=causal_type,
    )

    return True

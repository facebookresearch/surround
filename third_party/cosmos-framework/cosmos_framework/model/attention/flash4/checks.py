# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Flash Attention v4 (flash4) backend checks.
"""

from functools import partial

import torch

from cosmos_framework.model.attention.checks import attention_param_checks, attention_tensor_checks
from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED, flash4_kernels_available
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.utils import get_arch_tag, log_or_raise_error

FLASH4_ARCH_TAGS = (90,)
FLASH4_HEAD_DIMS = (64, 128)
FLASH4_DTYPES = [torch.float16, torch.bfloat16]


def flash4_attention_check(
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
    Input validation function for the flash4 backend.

    The backend is wired only for variable-length (sequence-packed) attention on SM90, as an
    alternative to FlashAttention-3 and NATTEN's Hopper kernel for packed calls.

    Parameters:
        query_shape (torch.Size): Shape of 4-D query tensor (`[batch, seqlen, heads, head_dim]`).

        key_shape (torch.Size): Shape of 4-D key tensor (`[batch, seqlen_kv, heads_kv, head_dim]`).

        value_shape (torch.Size): Shape of 4-D value tensor (`[batch, seqlen_kv, heads_kv, head_dim_v]`).

        dtype (torch.dtype): Data type of tensors.

        device (torch.device): Device of tensors.

        requires_grad (bool): Whether tensors require gradients (training vs inference).

        is_causal (bool): whether or not causal masking is enabled.

        causal_type (CausalType): causal masking mode. Choices: `CausalType.TopLeft`,
            `CausalType.BottomRight`. Required when `is_causal = True`.

        is_varlen (bool): whether or not a variable length (varlen) use case.

        deterministic (bool): Deterministic backward pass required, including through PyTorch's global
            deterministic mode: the FA4 backward follows neither, so callers fold that mode into this flag.

        raise_error (bool): whether to raise an error if any checks fail, instead of just
            returning False. Default is False.

    Returns:
        success (bool): whether use case is compatible with flash4 backend.

    """
    target_fn = partial(log_or_raise_error, raise_error=raise_error)

    if not FLASH4_SUPPORTED:
        target_fn(
            "Flash Attention v4 (flash4) is not supported in this environment. Run with debug logs to find out why, or choose another backend.",
            exception=RuntimeError,
        )
        return False

    arch_tag = get_arch_tag(device)
    if arch_tag not in FLASH4_ARCH_TAGS:
        target_fn(
            f"Flash Attention v4 (flash4) is only enabled for arch tags {FLASH4_ARCH_TAGS}, got {arch_tag=}.",
            exception=RuntimeError,
        )
        return False

    if not flash4_kernels_available():
        target_fn("Flash Attention v4 (flash4) kernels failed to load.", exception=RuntimeError)
        return False

    if not is_varlen:
        target_fn("Flash Attention v4 (flash4) is only wired for varlen attention.", exception=ValueError)
        return False

    if deterministic:
        target_fn("Flash Attention v4 (flash4) backend does not support deterministic mode.", exception=RuntimeError)
        return False

    if not attention_tensor_checks(
        query_shape=query_shape,
        key_shape=key_shape,
        value_shape=value_shape,
        dtype=dtype,
        requires_grad=requires_grad,
        supported_dtypes_forward=FLASH4_DTYPES,
        supported_dtypes_backward=FLASH4_DTYPES,
        supports_mla=False,
        supports_gqa_mqa=True,
        raise_error=raise_error,
        backend_name="Flash Attention v4 (flash4)",
    ):
        target_fn("Flash Attention v4 (flash4) does not support the given inputs.", exception=RuntimeError)
        return False

    if query_shape[1] == 0 or key_shape[1] == 0:
        target_fn("Flash Attention v4 (flash4) does not handle empty packed batches.", exception=ValueError)
        return False

    head_dim = query_shape[-1]
    if head_dim not in FLASH4_HEAD_DIMS:
        target_fn(
            f"Flash Attention v4 (flash4) backend supports head dims {FLASH4_HEAD_DIMS}, got {head_dim=}.",
            exception=ValueError,
        )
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

    if is_causal and causal_type not in [CausalType.BottomRight, CausalType.DontCare]:
        target_fn("Flash Attention v4 only supports bottom-right causal masking.", exception=ValueError)
        return False

    return True

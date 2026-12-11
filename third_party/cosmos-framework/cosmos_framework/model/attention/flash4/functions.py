# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Flash Attention v4 (flash4) backend: packed (varlen) attention on the CuTe DSL kernels from ``flash_attn.cute``.

The kernels are JIT-compiled Python, which torch.compile cannot trace, so they run behind opaque custom ops with an
explicit autograd formula. ``flash_attn.cute`` is imported on the first launch only.
"""

import torch
from torch import Tensor

from cosmos_framework.model.attention.checks import assert_universal_tensor_checks
from cosmos_framework.model.attention.flash4.checks import flash4_attention_check
from cosmos_framework.model.attention.masks import CausalType


# "fmha" in the op names lets selective activation checkpointing (default `save_ops_regex=["fmha"]`) keep the attention
# output instead of recomputing it, as it does for NATTEN's and MSLK's ops.
@torch.library.custom_op("cosmos_flash4::fmha_varlen_forward", mutates_args=(), device_types="cuda")
def _varlen_forward(
    query: Tensor,  # [total_q,H,D]
    key: Tensor,  # [total_kv,H_KV,D]
    value: Tensor,  # [total_kv,H_KV,D_V]
    cumulative_seqlen_Q: Tensor,
    cumulative_seqlen_KV: Tensor,
    max_seqlen_Q: int,
    max_seqlen_KV: int,
    scale: float,
    is_causal: bool,
    return_lse: bool,
) -> tuple[Tensor, Tensor]:  # ([total_q,H,D_V], [H,total_q])
    from flash_attn.cute.interface import _flash_attn_fwd

    # `return_lse` only tells the backward whether the logsumexp output carries a gradient; the kernel always returns it.
    del return_lse
    out, lse, *_ = _flash_attn_fwd(
        query,
        key,
        value,
        cu_seqlens_q=cumulative_seqlen_Q,
        cu_seqlens_k=cumulative_seqlen_KV,
        max_seqlen_q=max_seqlen_Q,
        max_seqlen_k=max_seqlen_KV,
        softmax_scale=scale,
        causal=is_causal,
        return_lse=True,
    )
    return out, lse


@_varlen_forward.register_fake
def _(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cumulative_seqlen_Q: Tensor,
    cumulative_seqlen_KV: Tensor,
    max_seqlen_Q: int,
    max_seqlen_KV: int,
    scale: float,
    is_causal: bool,
    return_lse: bool,
) -> tuple[Tensor, Tensor]:
    total_q, heads, _ = query.shape
    return query.new_empty((total_q, heads, value.shape[-1])), query.new_empty((heads, total_q), dtype=torch.float32)


@torch.library.custom_op("cosmos_flash4::fmha_varlen_backward", mutates_args=(), device_types="cuda")
def _varlen_backward(
    grad_output: Tensor,
    grad_lse: Tensor | None,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    lse: Tensor,
    cumulative_seqlen_Q: Tensor,
    cumulative_seqlen_KV: Tensor,
    max_seqlen_Q: int,
    max_seqlen_KV: int,
    scale: float,
    is_causal: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    from flash_attn.cute.interface import _flash_attn_bwd

    return _flash_attn_bwd(
        query,
        key,
        value,
        output,
        grad_output,
        lse,
        softmax_scale=scale,
        causal=is_causal,
        cu_seqlens_q=cumulative_seqlen_Q,
        cu_seqlens_k=cumulative_seqlen_KV,
        max_seqlen_q=max_seqlen_Q,
        max_seqlen_k=max_seqlen_KV,
        dlse=grad_lse,
    )


@_varlen_backward.register_fake
def _(
    grad_output: Tensor,
    grad_lse: Tensor | None,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    output: Tensor,
    lse: Tensor,
    cumulative_seqlen_Q: Tensor,
    cumulative_seqlen_KV: Tensor,
    max_seqlen_Q: int,
    max_seqlen_KV: int,
    scale: float,
    is_causal: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)


def _varlen_setup_context(ctx, inputs: tuple, output: tuple[Tensor, Tensor]) -> None:
    query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, *options, return_lse = inputs
    ctx.save_for_backward(query, key, value, *output, cumulative_seqlen_Q, cumulative_seqlen_KV)
    ctx.options = options  # max_seqlen_Q, max_seqlen_KV, scale, is_causal
    ctx.return_lse = return_lse


def _varlen_backward_formula(ctx, grad_output: Tensor, grad_lse: Tensor | None) -> tuple[Tensor | None, ...]:
    grad_lse = grad_lse.contiguous() if ctx.return_lse and grad_lse is not None else None
    grad_query, grad_key, grad_value = _varlen_backward(
        grad_output.contiguous(), grad_lse, *ctx.saved_tensors, *ctx.options
    )
    return grad_query, grad_key, grad_value, *([None] * (3 + len(ctx.options)))


_varlen_forward.register_autograd(_varlen_backward_formula, setup_context=_varlen_setup_context)


def flash4_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    is_causal: bool = False,
    causal_type: CausalType | None = None,
    scale: float | None = None,
    cumulative_seqlen_Q: Tensor | None = None,
    cumulative_seqlen_KV: Tensor | None = None,
    max_seqlen_Q: int | None = None,
    max_seqlen_KV: int | None = None,
    return_lse: bool = False,
    backend_kwargs: dict | None = None,
    deterministic: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """
    Runs Flash Attention v4 varlen attention on packed operands with the heads-last layout
        (`[1, total_tokens, heads, head_dim]`).

    Parameters and return values follow the other backends (see `flash3_attention`). The logsumexp
    tensor is returned as a non-contiguous `[1, total_tokens, heads]` view of the kernel output, so
    that `merge_attentions` can differentiate through it.
    """
    assert_universal_tensor_checks(query, key, value)
    if backend_kwargs:
        raise ValueError(f"Flash Attention v4 (flash4) takes no backend_kwargs, got {sorted(backend_kwargs)}.")

    assert flash4_attention_check(
        query_shape=query.shape,
        key_shape=key.shape,
        value_shape=value.shape,
        dtype=query.dtype,
        device=query.device,
        requires_grad=query.requires_grad or key.requires_grad or value.requires_grad,
        is_causal=is_causal,
        causal_type=causal_type,
        is_varlen=cumulative_seqlen_Q is not None,
        deterministic=deterministic or torch.are_deterministic_algorithms_enabled(),
        raise_error=True,
    )
    assert cumulative_seqlen_Q is not None and cumulative_seqlen_KV is not None
    assert max_seqlen_Q is not None and max_seqlen_KV is not None
    assert query.shape[0] == key.shape[0] == value.shape[0] == 1

    out, lse_ = _varlen_forward(
        query.squeeze(0),
        key.squeeze(0),
        value.squeeze(0),
        cumulative_seqlen_Q,
        cumulative_seqlen_KV,
        max_seqlen_Q,
        max_seqlen_KV,
        scale if scale is not None else query.shape[-1] ** -0.5,
        is_causal,
        return_lse,
    )
    output = out.unsqueeze(0)  # [1,total_tokens,H,Dv]
    if not return_lse:
        return output
    # NOTE: Do NOT call .contiguous on LSE; see `flash3_attention`.
    return output, lse_.unsqueeze(0).permute(0, 2, 1)  # [1,total_tokens,H]

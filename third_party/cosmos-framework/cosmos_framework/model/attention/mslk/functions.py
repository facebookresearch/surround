# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

MSLK Backend: intermediate APIs
Only safe to import when MSLK_SUPPORTED is True.
"""

import mslk.attention.cutlass_blackwell_fmha  # noqa: F401  (registers torch.ops.mslk.*)
import torch
from torch import Tensor

from cosmos_framework.model.attention.checks import assert_universal_tensor_checks
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.mslk.checks import mslk_attention_check
from cosmos_framework.model.attention.varlen import zero_rows_outside_pack


# Packed (varlen) calls go through these wrappers instead of MSLK's `cutlass_blackwell_fmha_fwd` op: that op declares
# the max sequence lengths as `int`, so torch.compile recompiles whenever a batch's longest sequence changes. Plain
# `int` annotations on a `torch.library.custom_op` become symbolic ints, and MSLK's C++ ops accept those.
# "fmha" in the op names lets selective activation checkpointing (default `save_ops_regex=["fmha"]`) keep the attention
# output instead of recomputing it, as it does for NATTEN's ops.
# The kernels write only rows inside the pack, so both wrappers zero the rows after it (context-parallel padding);
# left uninitialized, they turned Super's context-parallel losses and gradients into NaN.
@torch.library.custom_op("cosmos_mslk::fmha_varlen_forward", mutates_args=(), device_types="cuda")
def _varlen_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    cumulative_seqlen_Q: Tensor,
    cumulative_seqlen_KV: Tensor,
    max_seqlen_Q: int,
    max_seqlen_KV: int,
    scale: float,
    is_causal: bool,
    bottom_right: bool,
) -> tuple[Tensor, Tensor]:
    output, lse = torch.ops.mslk.fmha_fwd(
        query,
        key,
        value,
        cu_seqlens_q=cumulative_seqlen_Q,
        cu_seqlens_k=cumulative_seqlen_KV,
        max_seq_len_q=max_seqlen_Q,
        max_seq_len_k=max_seqlen_KV,
        softmax_scale=scale,
        causal=is_causal,
        bottom_right=bottom_right,
    )
    # MSLK returns the packed output as a view into a front-padded buffer; zeroing the padding rows also copies it
    # out, so the result matches the fake tensor (no storage offset) that compiled graphs index into.
    return (
        zero_rows_outside_pack(output, cumulative_seqlen_Q),  # [total_tokens_q,H,Dv]
        zero_rows_outside_pack(lse, cumulative_seqlen_Q, dim=-1),  # [1,H,total_tokens_q]
    )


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
    bottom_right: bool,
) -> tuple[Tensor, Tensor]:
    return torch.empty_like(query), query.new_empty((1, query.shape[1], query.shape[0]), dtype=torch.float32)


@torch.library.custom_op("cosmos_mslk::fmha_varlen_backward", mutates_args=(), device_types="cuda")
def _varlen_backward(
    grad_output: Tensor,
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
    bottom_right: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    grad_query, grad_key, grad_value = torch.ops.mslk.fmha_bwd(
        grad_output.contiguous(),
        query,
        key,
        value,
        output,
        lse,
        cu_seqlens_q=cumulative_seqlen_Q,
        cu_seqlens_k=cumulative_seqlen_KV,
        max_seq_len_q=max_seqlen_Q,
        max_seq_len_k=max_seqlen_KV,
        softmax_scale=scale,
        causal=is_causal,
        bottom_right=bottom_right,
    )
    return (
        zero_rows_outside_pack(grad_query, cumulative_seqlen_Q),
        zero_rows_outside_pack(grad_key, cumulative_seqlen_KV),
        zero_rows_outside_pack(grad_value, cumulative_seqlen_KV),
    )


@_varlen_backward.register_fake
def _(
    grad_output: Tensor,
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
    bottom_right: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    return torch.empty_like(query), torch.empty_like(key), torch.empty_like(value)


def _varlen_setup_context(ctx, inputs: tuple, output: tuple[Tensor, Tensor]) -> None:
    query, key, value, cumulative_seqlen_Q, cumulative_seqlen_KV, *options = inputs
    ctx.save_for_backward(query, key, value, *output, cumulative_seqlen_Q, cumulative_seqlen_KV)
    ctx.options = options  # max_seqlen_Q, max_seqlen_KV, scale, is_causal, bottom_right


def _varlen_backward_formula(ctx, grad_output: Tensor, grad_lse: Tensor | None) -> tuple[Tensor | None, ...]:
    # The logsumexp output carries no gradient (see `mslk_attention`).
    grad_query, grad_key, grad_value = _varlen_backward(grad_output, *ctx.saved_tensors, *ctx.options)
    return grad_query, grad_key, grad_value, *([None] * (2 + len(ctx.options)))


_varlen_forward.register_autograd(_varlen_backward_formula, setup_context=_varlen_setup_context)


def mslk_attention(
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
    Runs MSLK's CUTLASS Blackwell FMHA on given operands (Q, K, V) with the heads-last contiguous layout
        (`[batch, seqlen, heads, head_dim]`).

    Parameters:
        query (Tensor): 4-D query tensor, with the heads-last contiguous layout
            (`[batch, seqlen, heads, head_dim]`)

        key (Tensor): 4-D key tensor, with the heads-last contiguous layout
            (`[batch, seqlen_kv, heads_kv, head_dim]`)

        value (Tensor): 4-D value tensor, with heads-last contiguous layout
            (`[batch, seqlen_kv, heads_kv, head_dim_v]`)

        is_causal (bool): whether or not causal masking is enabled. Default is False.

        causal_type (CausalType): causal masking mode. Choices: `CausalType.TopLeft`,
            `CausalType.BottomRight`, `CausalType.DontCare`. Required when `is_causal = True`.

        scale (float | None): Dot product scale (attention scale). Defaults to head_dim ** -0.5.

        cumulative_seqlen_Q (Tensor | None): (varlen) Optional int32 1-D tensor with size `batch + 1`
            indicating the cumulative sum of number of query tokens in each batch, with an
            additional 0 element in the beginning. Must be passed together with
            `cumulative_seqlen_KV` and `max_seqlen_{Q,KV}`.

        cumulative_seqlen_KV (Tensor | None): (varlen) Optional int32 1-D tensor with size `batch + 1`
            indicating the cumulative sum of number of key/value tokens in each batch, with an
            additional 0 element in the beginning. Must be passed together with
            `cumulative_seqlen_Q` and `max_seqlen_{Q,KV}`.

        max_seqlen_Q (int | None): (varlen) Optional integer indicating the maximum query
            sequence length in all batches. Must be passed together with `cumulative_seqlen_{Q,KV}`
            and `max_seqlen_KV`.

        max_seqlen_KV (int | None): (varlen) Optional integer indicating the maximum key/value
            sequence length in all batches. Must be passed together with `cumulative_seqlen_{Q,KV}`
            and `max_seqlen_Q`.

    Other Parameters:
        return_lse (bool): Whether to return the logsumexp values. Default is False.

        backend_kwargs (dict | None): Not supported by this backend; must be None or empty.

        deterministic (bool): Deterministic backward pass required. Not supported by this backend, which also
            refuses to run while PyTorch's global deterministic mode is on.

    Returns:
        output (Tensor): 4-D output tensor, with the heads-last contiguous layout
            (`[batch, seqlen, heads, head_dim_v]`).

        logsumexp (Tensor): logsumexp tensor (`[batch, seqlen, heads]`, natural log, no gradient).
            Only returned when return_lse is True. Automatic backend selection does not route
            logsumexp requests here (see `UNVALIDATED_LSE_BACKENDS`).
    """

    is_varlen = cumulative_seqlen_Q is not None
    assert_universal_tensor_checks(query, key, value)
    assert mslk_attention_check(
        query_shape=query.shape,
        key_shape=key.shape,
        value_shape=value.shape,
        dtype=query.dtype,
        device=query.device,
        requires_grad=query.requires_grad or key.requires_grad or value.requires_grad,
        is_causal=is_causal,
        causal_type=causal_type,
        is_varlen=is_varlen,
        deterministic=deterministic or torch.are_deterministic_algorithms_enabled(),
        raise_error=True,
    )
    assert not backend_kwargs, f"MSLK Attention accepts no backend_kwargs, got {backend_kwargs}."

    scale = scale if scale is not None else query.shape[-1] ** -0.5
    # The kernel aligns causal masks to the bottom-right corner unless told otherwise; DontCare only occurs when
    # seqlen_q == seqlen_kv, where both alignments are identical.
    bottom_right = causal_type != CausalType.TopLeft

    if is_varlen:
        assert query.shape[0] == key.shape[0] == value.shape[0] == 1
        assert cumulative_seqlen_Q.dtype == cumulative_seqlen_KV.dtype == torch.int32
        assert max_seqlen_Q is not None and max_seqlen_KV is not None
        output, lse = _varlen_forward(
            query.squeeze(0).contiguous(),  # [total_tokens_q,H,D]
            key.squeeze(0).contiguous(),  # [total_tokens_kv,H_kv,D]
            value.squeeze(0).contiguous(),  # [total_tokens_kv,H_kv,Dv]
            cumulative_seqlen_Q,
            cumulative_seqlen_KV,
            max_seqlen_Q,
            max_seqlen_KV,
            scale,
            is_causal,
            bottom_right,
        )
        output = output.unsqueeze(0)  # [1,total_tokens_q,H,Dv]
    else:
        output, lse = torch.ops.mslk.cutlass_blackwell_fmha_fwd(
            q=query.contiguous(),
            k=key.contiguous(),
            v=value.contiguous(),
            cu_seqlens_q=None,
            cu_seqlens_k=None,
            max_seq_len_q=None,
            max_seq_len_k=None,
            softmax_scale=scale,
            causal=is_causal,
            seqlen_kv=None,
            page_table=None,
            bottom_right=bottom_right,
        )

    assert output.dim() == 4  # [B,N,H,Dv] or [1,total_tokens_q,H,Dv]
    assert lse.dim() == 3  # [B,H,N] or [1,H,total_tokens_q]

    if return_lse:
        return output, lse.permute(0, 2, 1)  # [B,N,H] or [1,total_tokens_q,H]

    return output

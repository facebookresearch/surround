# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

import math
from unittest import TestCase

import torch

from cosmos_framework.model.attention.flash4 import FLASH4_SUPPORTED, flash4_kernels_available
from cosmos_framework.model.attention.frontend import attention, merge_attentions
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.utils import get_arch_tag

_QUERY_HEADS = 8
_KV_HEADS = 2  # grouped-query attention, as in Cosmos Nano (32 query heads over 8 KV heads)
_HEAD_DIM = 128


def _packed(lengths: list[int], heads: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random bf16 [1, sum(lengths), heads, head_dim] tensor that requires grad, and its int32 cumulative offsets."""
    tensor = torch.randn(1, sum(lengths), heads, _HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    offsets = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], device="cuda", dtype=torch.int32)
    return tensor.requires_grad_(True), offsets


def _reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    query_lengths: list[int],
    key_lengths: list[int],
    is_causal: bool,
) -> torch.Tensor:
    """Float32 attention computed one packed sequence at a time; causal masks are bottom-right aligned."""
    group = query.shape[2] // key.shape[2]
    key = key.repeat_interleave(group, dim=2)
    value = value.repeat_interleave(group, dim=2)
    outputs = []
    query_start = key_start = 0
    for query_length, key_length in zip(query_lengths, key_lengths):
        q = query[0, query_start : query_start + query_length].float().transpose(0, 1)  # [H,Lq,D]
        k = key[0, key_start : key_start + key_length].float().transpose(0, 1)  # [H,Lk,D]
        v = value[0, key_start : key_start + key_length].float().transpose(0, 1)  # [H,Lk,D]
        scores = q @ k.transpose(1, 2) / math.sqrt(_HEAD_DIM)  # [H,Lq,Lk]
        if is_causal:
            future = torch.ones(query_length, key_length, device="cuda", dtype=torch.bool).triu(
                key_length - query_length + 1
            )
            scores = scores.masked_fill(future, float("-inf"))
        outputs.append((scores.softmax(-1) @ v).transpose(0, 1))  # [Lq,H,D]
        query_start += query_length
        key_start += key_length
    return torch.cat(outputs).unsqueeze(0)



def _reference_lse(query: torch.Tensor, key: torch.Tensor, lengths: list[int]) -> torch.Tensor:
    """Float32 natural-log logsumexp of the non-causal attention scores, `[1, total_tokens, heads]`."""
    key = key.repeat_interleave(query.shape[2] // key.shape[2], dim=2)
    lse = []
    for q, k in zip(query[0].split(lengths), key[0].split(lengths)):
        scores = q.float().transpose(0, 1) @ k.float().permute(1, 2, 0) / math.sqrt(_HEAD_DIM)  # [H,L,L]
        lse.append(scores.logsumexp(-1).transpose(0, 1))  # [L,H]
    return torch.cat(lse).unsqueeze(0)

class Flash4AttentionTest(TestCase):
    def setUp(self) -> None:
        if not (FLASH4_SUPPORTED and get_arch_tag() == 90 and flash4_kernels_available()):
            self.skipTest("requires an H100 (SM90) GPU and the FlashAttention-4 kernels")

    def _assert_matches_reference(self, query_lengths: list[int], key_lengths: list[int], is_causal: bool) -> None:
        torch.manual_seed(0)
        query, query_offsets = _packed(query_lengths, _QUERY_HEADS)
        key, key_offsets = _packed(key_lengths, _KV_HEADS)
        value, _ = _packed(key_lengths, _KV_HEADS)

        output = attention(
            query,
            key,
            value,
            is_causal=is_causal,
            causal_type=CausalType.BottomRight if is_causal else None,
            cumulative_seqlen_Q=query_offsets,
            cumulative_seqlen_KV=key_offsets,
            max_seqlen_Q=max(query_lengths),
            max_seqlen_KV=max(key_lengths),
            backend="flash4",
        )
        expected = _reference(query, key, value, query_lengths, key_lengths, is_causal)
        torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)

        output_grad = torch.randn_like(output)
        grads = torch.autograd.grad(output, (query, key, value), output_grad)
        expected_grads = torch.autograd.grad(expected, (query, key, value), output_grad.float())
        for grad, expected_grad in zip(grads, expected_grads):
            torch.testing.assert_close(grad.float(), expected_grad.float(), atol=5e-2, rtol=5e-2)

    def test_packed_generation_attention(self) -> None:
        # Each packed sample's queries attend to its own queries plus its text keys.
        self._assert_matches_reference([96, 160, 64], [128, 192, 64], is_causal=False)

    def test_packed_causal_self_attention(self) -> None:
        self._assert_matches_reference([64, 200, 33], [64, 200, 33], is_causal=True)

    def test_merged_attention_matches_concatenated_keys(self) -> None:
        # Surround's generation tokens attend to their own keys and to the understanding keys in two calls, merged through
        # the logsumexp. The merge updates the returned output and logsumexp in place, so they must stay views of the
        # tensors the kernel saved for backward.
        torch.manual_seed(0)
        query_lengths, own_lengths, other_lengths = [96, 160, 64], [96, 160, 64], [40, 72, 24]
        query, query_offsets = _packed(query_lengths, _QUERY_HEADS)
        own_key, own_offsets = _packed(own_lengths, _KV_HEADS)
        own_value, _ = _packed(own_lengths, _KV_HEADS)
        other_key, other_offsets = _packed(other_lengths, _KV_HEADS)
        other_value, _ = _packed(other_lengths, _KV_HEADS)

        def flash4(
            key: torch.Tensor, value: torch.Tensor, offsets: torch.Tensor, lengths: list[int]
        ) -> tuple[torch.Tensor, torch.Tensor]:
            return attention(
                query,
                key,
                value,
                cumulative_seqlen_Q=query_offsets,
                cumulative_seqlen_KV=offsets,
                max_seqlen_Q=max(query_lengths),
                max_seqlen_KV=max(lengths),
                return_lse=True,
                backend="flash4",
            )

        own_output, own_lse = flash4(own_key, own_value, own_offsets, own_lengths)
        other_output, other_lse = flash4(other_key, other_value, other_offsets, other_lengths)
        output, _ = merge_attentions(outputs=[own_output, other_output], lse_tensors=[own_lse, other_lse])

        def per_sample_concat(own: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
            own_parts = own[0].split(own_lengths)
            other_parts = other[0].split(other_lengths)
            return torch.cat([part for pair in zip(own_parts, other_parts) for part in pair]).unsqueeze(0)

        key_lengths = [own + other for own, other in zip(own_lengths, other_lengths)]
        expected = _reference(
            query,
            per_sample_concat(own_key, other_key),
            per_sample_concat(own_value, other_value),
            query_lengths,
            key_lengths,
            is_causal=False,
        )
        torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)

        inputs = (query, own_key, own_value, other_key, other_value)
        output_grad = torch.randn_like(output)
        grads = torch.autograd.grad(output, inputs, output_grad)
        expected_grads = torch.autograd.grad(expected, inputs, output_grad.float())
        for grad, expected_grad in zip(grads, expected_grads):
            torch.testing.assert_close(grad.float(), expected_grad.float(), atol=5e-2, rtol=5e-2)

    def test_logsumexp_and_its_gradient(self) -> None:
        torch.manual_seed(0)
        lengths = [96, 160, 64]
        query, offsets = _packed(lengths, _QUERY_HEADS)
        key, _ = _packed(lengths, _KV_HEADS)
        value, _ = _packed(lengths, _KV_HEADS)

        _, lse = attention(
            query,
            key,
            value,
            cumulative_seqlen_Q=offsets,
            cumulative_seqlen_KV=offsets,
            max_seqlen_Q=max(lengths),
            max_seqlen_KV=max(lengths),
            return_lse=True,
            backend="flash4",
        )
        expected = _reference_lse(query, key, lengths)
        torch.testing.assert_close(lse.float(), expected, atol=2e-2, rtol=2e-2)

        lse_grad = torch.randn_like(expected)
        grads = torch.autograd.grad(lse, (query, key), lse_grad)
        expected_grads = torch.autograd.grad(expected, (query, key), lse_grad)
        for grad, expected_grad in zip(grads, expected_grads):
            torch.testing.assert_close(grad.float(), expected_grad.float(), atol=5e-2, rtol=5e-2)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

import math
from unittest import skipUnless, TestCase

import torch

from cosmos_framework.model.attention.frontend import attention
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.mslk import MSLK_SUPPORTED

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
    """Float32 attention computed one packed sequence at a time; causal masks are top-left aligned."""
    group = query.shape[2] // key.shape[2]
    key = key.repeat_interleave(group, dim=2)  # query head h reads KV head h // group
    value = value.repeat_interleave(group, dim=2)
    outputs = []
    query_start = key_start = 0
    for query_length, key_length in zip(query_lengths, key_lengths):
        q = query[0, query_start : query_start + query_length].float().transpose(0, 1)  # [H,Lq,D]
        k = key[0, key_start : key_start + key_length].float().transpose(0, 1)  # [H,Lk,D]
        v = value[0, key_start : key_start + key_length].float().transpose(0, 1)  # [H,Lk,D]
        scores = q @ k.transpose(1, 2) / math.sqrt(_HEAD_DIM)  # [H,Lq,Lk]
        if is_causal:
            future = torch.ones(query_length, key_length, device="cuda", dtype=torch.bool).triu(1)
            scores = scores.masked_fill(future, float("-inf"))
        outputs.append((scores.softmax(-1) @ v).transpose(0, 1))  # [Lq,H,D]
        query_start += query_length
        key_start += key_length
    return torch.cat(outputs).unsqueeze(0)


@skipUnless(MSLK_SUPPORTED, "requires a data-center Blackwell GPU and the MSLK Blackwell attention ops")
class MslkAttentionTest(TestCase):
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
            causal_type=CausalType.TopLeft if is_causal else None,
            cumulative_seqlen_Q=query_offsets,
            cumulative_seqlen_KV=key_offsets,
            max_seqlen_Q=max(query_lengths),
            max_seqlen_KV=max(key_lengths),
            backend="mslk",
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

    def test_rows_after_the_pack_are_zero_in_output_and_gradients(self) -> None:
        # Context parallelism appends padding rows after the last packed sequence; the kernels never write them.
        torch.manual_seed(0)
        lengths, padding = [64, 200, 33], 3
        packed_tokens = sum(lengths)
        query, offsets = _packed(lengths, _QUERY_HEADS)
        key, _ = _packed(lengths, _KV_HEADS)
        value, _ = _packed(lengths, _KV_HEADS)
        padded = [
            torch.cat((tensor.detach(), torch.full_like(tensor[:, :padding], float("nan"))), dim=1).requires_grad_(True)
            for tensor in (query, key, value)
        ]

        output = attention(
            *padded,
            is_causal=True,
            causal_type=CausalType.TopLeft,
            cumulative_seqlen_Q=offsets,
            cumulative_seqlen_KV=offsets,
            max_seqlen_Q=max(lengths),
            max_seqlen_KV=max(lengths),
            backend="mslk",
        )
        expected = _reference(query, key, value, lengths, lengths, is_causal=True)
        torch.testing.assert_close(output[:, :packed_tokens].float(), expected, atol=2e-2, rtol=2e-2)
        self.assertEqual(int(torch.count_nonzero(output[:, packed_tokens:])), 0)

        output_grad = torch.randn_like(output)
        grads = torch.autograd.grad(output, padded, output_grad)
        expected_grads = torch.autograd.grad(expected, (query, key, value), output_grad[:, :packed_tokens].float())
        for grad, expected_grad in zip(grads, expected_grads):
            torch.testing.assert_close(grad[:, :packed_tokens].float(), expected_grad.float(), atol=5e-2, rtol=5e-2)
            self.assertEqual(int(torch.count_nonzero(grad[:, packed_tokens:])), 0)

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

from unittest import mock, TestCase

import torch

from cosmos_framework.model.attention.natten import functions


class NattenAttentionTest(TestCase):
    def test_compile_clones_shared_sequence_offsets(self) -> None:
        tensor = torch.zeros((1, 1, 1, 1))
        offsets = torch.tensor([0, 1], dtype=torch.int32)
        with (
            mock.patch.object(
                functions, "is_torch_compiling", return_value=True
            ),
            mock.patch.object(
                functions, "assert_universal_tensor_checks"
            ),
            mock.patch.object(
                functions, "natten_attention_check", return_value=True
            ),
            mock.patch.object(
                functions, "choose_natten_backend", return_value="cutlass-fmha"
            ),
            mock.patch.object(
                functions, "_natten_attention", return_value=tensor
            ) as attention,
        ):
            functions.natten_attention(
                tensor,
                tensor,
                tensor,
                cumulative_seqlen_Q=offsets,
                cumulative_seqlen_KV=offsets,
                max_seqlen_Q=1,
                max_seqlen_KV=1,
            )
        query_offsets = attention.call_args.kwargs["cumulative_seqlen_Q"]
        key_value_offsets = attention.call_args.kwargs["cumulative_seqlen_KV"]

        self.assertIsNot(query_offsets, key_value_offsets)
        torch.testing.assert_close(query_offsets, key_value_offsets)

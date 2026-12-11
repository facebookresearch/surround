# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

from unittest import TestCase

import torch

from cosmos_framework.model.attention.varlen import zero_rows_outside_pack


class ZeroRowsOutsidePackTest(TestCase):
    def test_zeroes_rows_after_the_last_sequence_along_tokens(self) -> None:
        tensor = torch.full((7, 2, 3), float("nan"))
        tensor[:5] = torch.arange(30, dtype=torch.float32).view(5, 2, 3)
        offsets = torch.tensor([0, 2, 5], dtype=torch.int32)

        result = zero_rows_outside_pack(tensor, offsets)

        torch.testing.assert_close(result[:5], tensor[:5])
        self.assertEqual(int(torch.count_nonzero(result[5:])), 0)
        self.assertTrue(bool(torch.isnan(tensor[5:]).all()))  # the input is left untouched

    def test_zeroes_trailing_entries_along_a_later_dimension(self) -> None:
        lse = torch.ones(1, 4, 6)  # [1,heads,tokens]
        offsets = torch.tensor([0, 3, 4], dtype=torch.int32)

        result = zero_rows_outside_pack(lse, offsets, dim=-1)

        self.assertTrue(bool((result[..., :4] == 1).all()))
        self.assertEqual(int(torch.count_nonzero(result[..., 4:])), 0)

    def test_full_pack_is_unchanged(self) -> None:
        tensor = torch.randn(5, 3)
        offsets = torch.tensor([0, 5], dtype=torch.int32)

        torch.testing.assert_close(zero_rows_outside_pack(tensor, offsets), tensor)

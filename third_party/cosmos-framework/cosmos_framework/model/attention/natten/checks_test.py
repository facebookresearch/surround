# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import os
from unittest import mock, TestCase

import torch

from cosmos_framework.model.attention.natten import checks


class BlackwellBackendSelectionTest(TestCase):
    def setUp(self) -> None:
        checks.choose_natten_backend.cache_clear()

    def tearDown(self) -> None:
        checks.choose_natten_backend.cache_clear()

    def _choose_backend(self) -> str | None:
        with (
            mock.patch.object(checks, "get_arch_tag", return_value=103),
            mock.patch.object(checks, "get_natten_version", return_value="0.21.6"),
            mock.patch.object(checks, "natten_version_satisfies", return_value=True),
        ):
            return checks.choose_natten_backend(
                query_shape=torch.Size([1, 128, 16, 128]),
                key_shape=torch.Size([1, 128, 16, 128]),
                value_shape=torch.Size([1, 128, 16, 128]),
                dtype=torch.bfloat16,
                device=torch.device("cuda"),
                requires_grad=True,
                is_causal=True,
                is_varlen=True,
            )

    def test_default_selects_blackwell_on_sm103(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(checks._DISABLE_BLACKWELL_ENV, None)
            self.assertEqual(self._choose_backend(), "blackwell-fmha")

    def test_disable_blackwell_falls_back_to_cutlass(self) -> None:
        with mock.patch.dict(
            os.environ, {checks._DISABLE_BLACKWELL_ENV: "1"}, clear=False
        ):
            self.assertEqual(self._choose_backend(), "cutlass-fmha")

    def test_rejects_invalid_disable_value(self) -> None:
        with mock.patch.dict(
            os.environ, {checks._DISABLE_BLACKWELL_ENV: "true"}, clear=False
        ):
            with self.assertRaisesRegex(ValueError, "must be 0 or 1"):
                self._choose_backend()

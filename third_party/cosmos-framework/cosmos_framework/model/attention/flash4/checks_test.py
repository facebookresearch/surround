# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

import os
import sys
from unittest import mock, TestCase

import torch

from cosmos_framework.model.attention import backends, flash4
from cosmos_framework.model.attention.flash4.functions import flash4_attention
from cosmos_framework.model.attention.flash4 import checks
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.utils import torch_deterministic_mode

_PACKED_GQA = {
    "query_shape": torch.Size([1, 4096, 32, 128]),
    "key_shape": torch.Size([1, 4096, 8, 128]),
    "value_shape": torch.Size([1, 4096, 8, 128]),
    "dtype": torch.bfloat16,
    "device": torch.device("cuda"),
    "requires_grad": True,
    "is_causal": False,
    "causal_type": None,
    "is_varlen": True,
}


class Flash4CheckTest(TestCase):
    def _check(self, arch_tag: int = 90, **overrides: object) -> bool:
        with (
            mock.patch.object(checks, "FLASH4_SUPPORTED", True),
            mock.patch.object(checks, "flash4_kernels_available", return_value=True),
            mock.patch.object(checks, "get_arch_tag", return_value=arch_tag),
        ):
            return checks.flash4_attention_check(**{**_PACKED_GQA, **overrides})

    def test_accepts_packed_gqa_training_on_sm90(self) -> None:
        self.assertTrue(self._check())

    def test_accepts_bottom_right_causal(self) -> None:
        self.assertTrue(self._check(is_causal=True, causal_type=CausalType.BottomRight))

    def test_rejects_top_left_causal(self) -> None:
        self.assertFalse(self._check(is_causal=True, causal_type=CausalType.TopLeft))

    def test_rejects_other_architectures(self) -> None:
        for arch_tag in (80, 100, 103):
            with self.subTest(arch_tag=arch_tag):
                self.assertFalse(self._check(arch_tag=arch_tag))

    def test_rejects_dense_attention(self) -> None:
        self.assertFalse(self._check(is_varlen=False))

    def test_rejects_deterministic_mode(self) -> None:
        self.assertFalse(self._check(deterministic=True))

    def test_rejects_empty_packed_batch(self) -> None:
        empty_kv = torch.Size([1, 0, 8, 128])
        self.assertFalse(
            self._check(
                query_shape=torch.Size([1, 0, 32, 128]),
                key_shape=empty_kv,
                value_shape=empty_kv,
                requires_grad=False,
            )
        )

    def test_rejects_when_kernels_fail_to_load(self) -> None:
        with (
            mock.patch.object(checks, "FLASH4_SUPPORTED", True),
            mock.patch.object(checks, "flash4_kernels_available", return_value=False),
            mock.patch.object(checks, "get_arch_tag", return_value=90),
        ):
            self.assertFalse(checks.flash4_attention_check(**_PACKED_GQA))

    def test_unloadable_kernels_report_unavailable(self) -> None:
        flash4.flash4_kernels_available.cache_clear()
        try:
            with mock.patch.dict(sys.modules, {"flash_attn.cute.interface": None}):
                self.assertFalse(flash4.flash4_kernels_available())
        finally:
            flash4.flash4_kernels_available.cache_clear()

    def test_rejects_unsupported_head_dim(self) -> None:
        shape = torch.Size([1, 4096, 8, 96])
        self.assertFalse(self._check(query_shape=torch.Size([1, 4096, 32, 96]), key_shape=shape, value_shape=shape))

    def test_rejects_when_kernels_are_missing(self) -> None:
        with mock.patch.object(checks, "FLASH4_SUPPORTED", False):
            self.assertFalse(checks.flash4_attention_check(**_PACKED_GQA))


class Flash4BackendOrderTest(TestCase):
    def test_sm90_prefers_flash4_over_natten(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("I4_ATTN_BACKENDS", None)
            self.assertEqual(backends.get_backend_list(90), ["flash3", "cudnn", "flash4", "natten", "flash2"])

    def test_environment_can_disable_flash4(self) -> None:
        with mock.patch.dict(os.environ, {"I4_ATTN_BACKENDS": "-flash4"}, clear=False):
            self.assertEqual(backends.get_backend_list(90), ["flash3", "cudnn", "natten", "flash2"])


class Flash4GlobalDeterministicModeTest(TestCase):
    """PyTorch's global deterministic mode keeps packed attention off FA4, whose backward ignores it."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("I4_ATTN_BACKENDS", None)
        backends.choose_backend.cache_clear()
        self.addCleanup(backends.choose_backend.cache_clear)
        for patcher in (
            mock.patch.object(checks, "FLASH4_SUPPORTED", True),
            mock.patch.object(checks, "flash4_kernels_available", return_value=True),
            mock.patch.object(checks, "get_arch_tag", return_value=90),
            mock.patch.object(backends, "get_arch_tag", return_value=90),
            mock.patch.dict(backends.BACKEND_CHECK_MAP, {"natten": lambda **kwargs: True}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _choose(self, deterministic_algorithms: bool, backend: str | None = None) -> str | None:
        return backends.choose_backend(
            **_PACKED_GQA,
            backend=backend,
            raise_error=False,
            deterministic_algorithms=deterministic_algorithms,
        )

    def test_global_deterministic_mode_skips_flash4_for_identical_inputs(self) -> None:
        self.assertEqual(self._choose(deterministic_algorithms=False), "flash4")
        self.assertEqual(self._choose(deterministic_algorithms=True), "natten")

    def test_global_deterministic_mode_refuses_explicit_flash4(self) -> None:
        self.assertIsNone(self._choose(deterministic_algorithms=True, backend="flash4"))

    def test_direct_call_refuses_global_deterministic_mode(self) -> None:
        query = torch.zeros(1, 256, 8, 128, dtype=torch.bfloat16)
        key_value = torch.zeros(1, 256, 2, 128, dtype=torch.bfloat16)
        offsets = torch.tensor([0, 128, 256], dtype=torch.int32)
        with torch_deterministic_mode(), self.assertRaises(RuntimeError):
            flash4_attention(
                query,
                key_value,
                key_value,
                cumulative_seqlen_Q=offsets,
                cumulative_seqlen_KV=offsets,
                max_seqlen_Q=128,
                max_seqlen_KV=128,
            )

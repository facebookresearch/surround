# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

import os
import sys
import types
from unittest import mock, TestCase

import torch

from cosmos_framework.model.attention import backends, frontend, mslk
from cosmos_framework.model.attention.masks import CausalType
from cosmos_framework.model.attention.mslk import checks
from cosmos_framework.model.attention.mslk.functions import mslk_attention
from cosmos_framework.model.attention.utils import torch_deterministic_mode

# One GB300 rank's packed attention in a Surround training step (Cosmos Nano: 32 query heads over 8 KV heads):
# generation queries are the clips' video tokens, and their keys/values also include the clips' text tokens; the text
# tokens run causal self-attention.
_GENERATION_QUERY = torch.Size([1, 111830, 32, 128])
_GENERATION_KEY_VALUE = torch.Size([1, 113352, 8, 128])
_TEXT_QUERY = torch.Size([1, 1522, 32, 128])
_TEXT_KEY_VALUE = torch.Size([1, 1522, 8, 128])
_EMPTY_QUERY = torch.Size([1, 0, 8, 128])
_EMPTY_KEY_VALUE = torch.Size([1, 0, 2, 128])


def _check(
    query_shape: torch.Size = _GENERATION_QUERY,
    key_shape: torch.Size = _GENERATION_KEY_VALUE,
    arch_tag: int = 103,
    supported: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    is_causal: bool = False,
    causal_type: CausalType | None = None,
    deterministic: bool = False,
    requires_grad: bool = True,
) -> bool:
    with (
        mock.patch.object(checks, "MSLK_SUPPORTED", supported),
        mock.patch.object(checks, "get_arch_tag", return_value=arch_tag),
    ):
        return checks.mslk_attention_check(
            query_shape=query_shape,
            key_shape=key_shape,
            value_shape=key_shape,
            dtype=dtype,
            device=torch.device("cuda"),
            requires_grad=requires_grad,
            is_causal=is_causal,
            causal_type=causal_type,
            is_varlen=True,
            deterministic=deterministic,
        )


def _small_packed_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two packed sequences of 128 tokens on CPU: query [1,256,8,128], key/value [1,256,2,128], int32 offsets."""
    query = torch.zeros(1, 256, 8, 128, dtype=torch.bfloat16)
    key_value = torch.zeros(1, 256, 2, 128, dtype=torch.bfloat16)
    return query, key_value, key_value, torch.tensor([0, 128, 256], dtype=torch.int32)


class MslkSupportTest(TestCase):
    def test_rejects_mslk_imported_without_native_ops(self) -> None:
        # Python-only MSLK builds and failed native loads still import the package.
        self.assertFalse(self._supported(native_ops={}))

    def test_accepts_mslk_with_native_ops(self) -> None:
        self.assertTrue(self._supported(native_ops={op: object() for op in mslk.MSLK_NATIVE_OPS}))

    def _supported(self, native_ops: dict[str, object]) -> bool:
        package = ("mslk", "mslk.attention", "mslk.attention.cutlass_blackwell_fmha")
        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "get_device_capability", return_value=(10, 3)),
            mock.patch.dict(sys.modules, {name: types.ModuleType(name) for name in package}),
            mock.patch.object(torch, "ops", types.SimpleNamespace(mslk=types.SimpleNamespace(**native_ops))),
        ):
            return mslk.mslk_supported()


class MslkAttentionCheckTest(TestCase):
    def test_accepts_packed_generation_attention_on_sm103(self) -> None:
        self.assertTrue(_check())

    def test_accepts_packed_causal_text_attention_on_sm100(self) -> None:
        self.assertTrue(
            _check(_TEXT_QUERY, _TEXT_KEY_VALUE, arch_tag=100, is_causal=True, causal_type=CausalType.TopLeft)
        )

    def test_rejects_hopper(self) -> None:
        self.assertFalse(_check(arch_tag=90))

    def test_rejects_when_mslk_is_unavailable(self) -> None:
        self.assertFalse(_check(supported=False))

    def test_rejects_float32(self) -> None:
        self.assertFalse(_check(dtype=torch.float32))

    def test_rejects_unsupported_head_dim(self) -> None:
        shape = torch.Size([1, 1024, 32, 96])
        self.assertFalse(_check(shape, shape))

    def test_rejects_kv_heads_that_do_not_divide_query_heads(self) -> None:
        self.assertFalse(_check(key_shape=torch.Size([1, 113352, 6, 128])))

    def test_rejects_more_queries_than_keys(self) -> None:
        self.assertFalse(_check(torch.Size([1, 2048, 32, 128]), torch.Size([1, 1024, 32, 128])))

    def test_rejects_backward_with_too_few_queries(self) -> None:
        shape = torch.Size([1, 4, 32, 128])
        self.assertFalse(_check(shape, shape))

    def test_rejects_deterministic_backward(self) -> None:
        self.assertFalse(_check(deterministic=True))

    def test_rejects_empty_packed_inputs(self) -> None:
        self.assertFalse(_check(_EMPTY_QUERY, _EMPTY_KEY_VALUE, requires_grad=False))


class BlackwellBackendSelectionTest(TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("I4_ATTN_BACKENDS", None)
        backends.choose_backend.cache_clear()

    def test_mslk_precedes_natten_on_blackwell(self) -> None:
        for arch_tag in (100, 103):
            self.assertEqual(backends.get_backend_list(arch_tag), ["cudnn", "mslk", "natten", "flash2"])

    def test_hopper_backends_exclude_mslk(self) -> None:
        self.assertNotIn("mslk", backends.get_backend_list(90))

    def test_ban_list_restores_the_natten_fallback(self) -> None:
        os.environ["I4_ATTN_BACKENDS"] = "-mslk"
        self.assertEqual(backends.get_backend_list(103), ["cudnn", "natten", "flash2"])

    def test_packed_attention_selects_mslk_on_sm103(self) -> None:
        self.assertEqual(self._choose_packed_backend(return_lse=False), "mslk")

    def test_logsumexp_requests_skip_mslk(self) -> None:
        # Three-way attention merges logsumexps; MSLK's has not been validated with `merge_attentions`.
        self.assertEqual(self._choose_packed_backend(return_lse=True), "natten")

    def test_empty_packed_inputs_fall_back_to_natten(self) -> None:
        self.assertEqual(
            self._choose_packed_backend(query_shape=_EMPTY_QUERY, key_shape=_EMPTY_KEY_VALUE, requires_grad=False),
            "natten",
        )

    def test_global_deterministic_mode_skips_mslk_for_identical_inputs(self) -> None:
        self.assertEqual(self._choose_packed_backend(), "mslk")
        self.assertEqual(self._choose_packed_backend(deterministic_algorithms=True), "natten")

    def test_global_deterministic_mode_refuses_explicit_mslk(self) -> None:
        self.assertIsNone(self._choose_packed_backend(deterministic_algorithms=True, backend="mslk"))

    def _choose_packed_backend(
        self,
        query_shape: torch.Size = _GENERATION_QUERY,
        key_shape: torch.Size = _GENERATION_KEY_VALUE,
        requires_grad: bool = True,
        return_lse: bool = False,
        deterministic_algorithms: bool = False,
        backend: str | None = None,
    ) -> str | None:
        with (
            mock.patch.object(checks, "MSLK_SUPPORTED", True),
            mock.patch.object(checks, "get_arch_tag", return_value=103),
            mock.patch.object(backends, "get_arch_tag", return_value=103),
            mock.patch.dict(backends.BACKEND_CHECK_MAP, {"natten": lambda **kwargs: True}),
        ):
            return backends.choose_backend(
                query_shape=query_shape,
                key_shape=key_shape,
                value_shape=key_shape,
                dtype=torch.bfloat16,
                device=torch.device("cuda"),
                requires_grad=requires_grad,
                is_causal=False,
                causal_type=None,
                is_varlen=True,
                backend=backend,
                raise_error=False,
                return_lse=return_lse,
                deterministic_algorithms=deterministic_algorithms,
            )


class GlobalDeterministicModeTest(TestCase):
    """PyTorch's global deterministic mode keeps packed attention off MSLK, whose backward ignores it."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("I4_ATTN_BACKENDS", None)
        backends.choose_backend.cache_clear()
        for patcher in (
            mock.patch.object(checks, "MSLK_SUPPORTED", True),
            mock.patch.object(checks, "get_arch_tag", return_value=103),
            mock.patch.object(backends, "get_arch_tag", return_value=103),
            mock.patch.dict(backends.BACKEND_CHECK_MAP, {"natten": lambda **kwargs: True}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_frontend_toggles_backend_for_identical_inputs(self) -> None:
        # The cached backend choice must not outlive a change of the global mode.
        query, key, value, offsets = _small_packed_inputs()
        fake_backends = {"mslk": lambda **kwargs: "mslk", "natten": lambda **kwargs: "natten"}

        def run() -> str:
            return frontend.attention(
                query,
                key,
                value,
                cumulative_seqlen_Q=offsets,
                cumulative_seqlen_KV=offsets,
                max_seqlen_Q=128,
                max_seqlen_KV=128,
            )

        with mock.patch.dict(frontend.BACKEND_MAP, fake_backends):
            self.assertEqual(run(), "mslk")
            with torch_deterministic_mode():
                self.assertEqual(run(), "natten")
            self.assertEqual(run(), "mslk")

    def test_direct_call_refuses_global_deterministic_mode(self) -> None:
        query, key, value, offsets = _small_packed_inputs()
        with torch_deterministic_mode(), self.assertRaises(ValueError):
            mslk_attention(
                query,
                key,
                value,
                cumulative_seqlen_Q=offsets,
                cumulative_seqlen_KV=offsets,
                max_seqlen_Q=128,
                max_seqlen_KV=128,
            )

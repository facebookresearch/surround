# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Tests for FSDP2 fp32 master weights in the VFM network (``OmniMoTModelConfig.fsdp_master_weights``)."""

import tempfile
from types import SimpleNamespace
from unittest import mock, TestCase

import torch
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.fsdp import MixedPrecisionPolicy

from cosmos_framework.configs.base.defaults.activation_checkpointing import ActivationCheckpointingConfig
from cosmos_framework.configs.base.defaults.compile import CompileConfig
from cosmos_framework.configs.base.defaults.parallelism import ParallelismConfig
from cosmos_framework.model.generator.mot import parallelize_unified_mot as unified_mot_parallelism
from cosmos_framework.model.generator.mot import parallelize_vfm_network as vfm_parallelism
from cosmos_framework.utils.generator.optimizer import build_optimizer

_MASTER_WEIGHT_POLICY = MixedPrecisionPolicy(
    param_dtype=torch.bfloat16, reduce_dtype=torch.float32, cast_forward_inputs=False
)
_ADAMW = {"lr": 1e-3, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.05, "fused": True}


def _net_dtype_and_policy(
    fsdp_master_weights: bool, *, inference: bool = False, dp_enabled: bool = True
) -> tuple[torch.dtype, MixedPrecisionPolicy]:
    config = SimpleNamespace(
        fsdp_master_weights=fsdp_master_weights,
        parallelism=ParallelismConfig(enable_inference_mode=inference),
    )
    return vfm_parallelism.net_dtype_and_mp_policy(config, torch.bfloat16, SimpleNamespace(dp_enabled=dp_enabled))


class NetDtypeAndPolicyTest(TestCase):
    def test_default_stores_parameters_in_compute_precision(self) -> None:
        self.assertEqual(_net_dtype_and_policy(False), (torch.bfloat16, MixedPrecisionPolicy()))

    def test_master_weights_store_fp32_and_compute_in_bf16(self) -> None:
        self.assertEqual(_net_dtype_and_policy(True), (torch.float32, _MASTER_WEIGHT_POLICY))

    def test_inference_keeps_compute_precision(self) -> None:
        self.assertEqual(_net_dtype_and_policy(True, inference=True), (torch.bfloat16, MixedPrecisionPolicy()))

    def test_without_fsdp_keeps_compute_precision(self) -> None:
        # Single-process tools, such as checkpoint export, build the model without FSDP.
        self.assertEqual(_net_dtype_and_policy(True, dp_enabled=False), (torch.bfloat16, MixedPrecisionPolicy()))


class FsdpWrappingTest(TestCase):
    def test_every_fsdp_unit_gets_the_policy(self) -> None:
        network = nn.Module()
        network.language_model = nn.Module()
        network.language_model.model = nn.Module()
        network.language_model.model.layers = nn.ModuleList([nn.Linear(2, 2), nn.Linear(2, 2)])
        parallel_dims = SimpleNamespace(dp_enabled=True, cp_enabled=False, dp_mesh=mock.sentinel.mesh)

        with (
            mock.patch.object(unified_mot_parallelism, "fully_shard") as shard_block,
            mock.patch.object(unified_mot_parallelism, "register_fsdp_forward_method"),
            mock.patch.object(vfm_parallelism, "fully_shard", side_effect=lambda module, **_: module) as shard_root,
            mock.patch.object(vfm_parallelism, "register_fsdp_forward_method"),
        ):
            vfm_parallelism.parallelize_vfm_network(
                network,
                parallel_dims,
                CompileConfig(enabled=False),
                ActivationCheckpointingConfig(mode="none"),
                mp_policy=_MASTER_WEIGHT_POLICY,
            )

        self.assertEqual([call.kwargs["mp_policy"] for call in shard_block.call_args_list], [_MASTER_WEIGHT_POLICY] * 2)
        self.assertEqual(shard_root.call_args.kwargs["mp_policy"], _MASTER_WEIGHT_POLICY)


class _Model(nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.net = nn.Linear(4, 3).to(dtype)


class CheckpointCompatibilityTest(TestCase):
    def test_bf16_checkpoint_loads_into_fp32_master_weights(self) -> None:
        # A bf16 checkpoint (the Cosmos base, or a GB300 run before master weights) warm-starts or resumes into fp32.
        torch.manual_seed(0)
        bf16_model = _Model(torch.bfloat16)
        bf16_optimizer = build_optimizer(bf16_model, "AdamW", **_ADAMW)
        for _ in range(2):
            for param in bf16_model.parameters():
                param.grad = torch.randn_like(param)
            bf16_optimizer.step()
        fp32_model = _Model(torch.float32)
        fp32_optimizer = build_optimizer(fp32_model, "AdamW", **_ADAMW)

        with tempfile.TemporaryDirectory() as directory:
            dcp.save(
                {"model": bf16_model.state_dict(), "optim": bf16_optimizer.state_dict()},
                checkpoint_id=directory,
                no_dist=True,
            )
            loaded = {"model": fp32_model.state_dict(), "optim": fp32_optimizer.state_dict()}
            dcp.load(loaded, checkpoint_id=directory, no_dist=True)
        fp32_model.load_state_dict(loaded["model"])
        fp32_optimizer.load_state_dict(loaded["optim"])

        (bf16_adamw,), (fp32_adamw,) = bf16_optimizer.optimizers, fp32_optimizer.optimizers
        for bf16_param, fp32_param in zip(bf16_model.parameters(), fp32_model.parameters()):
            self.assertEqual(fp32_param.dtype, torch.float32)
            torch.testing.assert_close(fp32_param.detach(), bf16_param.detach().float(), rtol=0, atol=0)
            for key in ("exp_avg", "exp_avg_sq"):
                restored = fp32_adamw.state[fp32_param][key]
                self.assertEqual(restored.dtype, torch.float32)
                torch.testing.assert_close(restored, bf16_adamw.state[bf16_param][key].float(), rtol=0, atol=0)

    def test_fp32_checkpoint_loads_into_bf16_inference_model(self) -> None:
        # Inference weights equal the training compute weights: the fp32 master weights cast to bf16.
        torch.manual_seed(0)
        fp32_model = _Model(torch.float32)
        bf16_model = _Model(torch.bfloat16)

        with tempfile.TemporaryDirectory() as directory:
            dcp.save({"model": fp32_model.state_dict()}, checkpoint_id=directory, no_dist=True)
            loaded = {"model": bf16_model.state_dict()}
            dcp.load(loaded, checkpoint_id=directory, no_dist=True)
        bf16_model.load_state_dict(loaded["model"])

        for fp32_param, bf16_param in zip(fp32_model.parameters(), bf16_model.parameters()):
            self.assertEqual(bf16_param.dtype, torch.bfloat16)
            torch.testing.assert_close(bf16_param.detach(), fp32_param.detach().to(torch.bfloat16), rtol=0, atol=0)

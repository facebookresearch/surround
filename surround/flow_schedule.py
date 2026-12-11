# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Flow-matching train-time schedules Cosmos's ``RectifiedFlow`` lacks: Wan's noise levels and BSMNTW.

DiffSynth-Studio trains Wan with ``FlowMatchScheduler(template="Wan")``
(``diffsynth/diffusion/flow_match.py``).
Its training draws each sample's noise level uniformly from the 1000 levels ``1 - i/1000``,
warped by the shift (``set_timesteps_wan``). It scales the sample's loss by DiffSynth's BSMNTW
weight (``set_training_weight``), a bell over the timestep, ``exp(-2((t - 500)/1000)^2)``, minus
its minimum over the levels and normalized to mean one over them. DiffSynth never expands BSMNTW;
it reads as bell-shaped, mean-normalized timestep weighting.

The names follow Cosmos's. ``"wan"`` joins the train-time distributions Cosmos names after their
models (``"waver"``, ``"ltx2"``), and ``"bsmntw"`` its train-time weights (``"uniform"``). Both
replace a ``RectifiedFlow``'s ``train_time_sampler`` and ``train_time_weight`` in place, so this
module imports nothing from Cosmos and stays testable on CPU.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Final

import torch

WAN_TRAIN_TIME_DISTRIBUTION: Final[str] = "wan"
BSMNTW_TRAIN_TIME_WEIGHT: Final[str] = "bsmntw"
NUM_TRAIN_TIMESTEPS: Final[int] = 1000


def shift_sigmas(raw: torch.Tensor, shift: torch.Tensor | float) -> torch.Tensor:
    return shift * raw / (1 + (shift - 1) * raw)


def wan_training_sigmas(shift: float) -> torch.Tensor:
    """The 1000 training noise levels, from pure noise down: ``shift(1 - i/1000)``."""
    raw = (
        1 - torch.arange(NUM_TRAIN_TIMESTEPS, dtype=torch.float64) / NUM_TRAIN_TIMESTEPS
    )
    return shift_sigmas(raw, shift)


class WanTrainTimeSampler:
    """Draw each sample's noise level uniformly from Wan's levels, warped by its own shift."""

    def __call__(
        self,
        batch_size: int,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
        generator: torch.Generator | None = None,
        shifts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if shifts is None:
            raise ValueError(
                "the Wan train-time distribution needs one shift per sample"
            )
        index = torch.randint(
            0, NUM_TRAIN_TIMESTEPS, (batch_size,), generator=generator
        )
        raw = 1 - index.to(torch.float64) / NUM_TRAIN_TIMESTEPS
        sigmas = shift_sigmas(raw, shifts.detach().to("cpu", torch.float64))
        return sigmas.to(device=device, dtype=dtype)


class BsmntwTrainTimeWeight:
    """DiffSynth's BSMNTW loss weight over one shift's Wan levels, read at the nearest level."""

    def __init__(self, shift: float) -> None:
        self.timesteps: torch.Tensor = wan_training_sigmas(shift) * NUM_TRAIN_TIMESTEPS
        bell = torch.exp(
            -2 * ((self.timesteps - NUM_TRAIN_TIMESTEPS / 2) / NUM_TRAIN_TIMESTEPS) ** 2
        )
        bell = bell - bell.min()
        self.weights: torch.Tensor = bell * (NUM_TRAIN_TIMESTEPS / bell.sum())
        # Cosmos weighs each vision item's loss separately, so copy the tables to a device once.
        self._tables_by_device: dict[
            torch.device, tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def tables_on(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The timestep and weight tables on ``device``, copied there on first use."""
        tables = self._tables_by_device.get(device)
        if tables is None:
            tables = (self.timesteps.to(device), self.weights.to(device))
            self._tables_by_device[device] = tables
        return tables

    def __call__(
        self, timesteps: torch.Tensor, tensor_kwargs: Mapping[str, Any]
    ) -> torch.Tensor:
        levels, weights = self.tables_on(timesteps.device)
        nearest = (
            (levels.unsqueeze(0) - timesteps.detach().reshape(-1, 1).to(levels.dtype))
            .abs()
            .argmin(dim=1)
        )
        return weights[nearest].reshape(timesteps.shape).to(**tensor_kwargs)


def validate_train_time_schedule(distribution: str | None, weight: str | None) -> None:
    if distribution not in (None, WAN_TRAIN_TIME_DISTRIBUTION):
        raise ValueError(f"unknown train_time_distribution {distribution!r}")
    if weight not in (None, BSMNTW_TRAIN_TIME_WEIGHT):
        raise ValueError(f"unknown train_time_weight {weight!r}")
    if (
        weight == BSMNTW_TRAIN_TIME_WEIGHT
        and distribution != WAN_TRAIN_TIME_DISTRIBUTION
    ):
        # BSMNTW is a table over the Wan levels, normalized to mean one under their uniform draw;
        # other distributions draw between the levels and away from that mean.
        raise ValueError(
            "the BSMNTW train-time weight requires the Wan train-time distribution"
        )


def install_train_time_schedule(
    flows: Iterable[Any],
    *,
    distribution: str | None,
    weight: str | None,
    shift: object,
) -> None:
    """Replace the sampler and/or loss weight of Cosmos ``RectifiedFlow``s.

    ``None`` keeps the flow's own, built from the model config. ``shift`` is the config's training
    shift; BSMNTW weights are normalized over the Wan levels of one shift, so they require the Wan
    distribution and a single integer shift rather than a per-resolution table.
    """
    validate_train_time_schedule(distribution, weight)
    sampler = (
        WanTrainTimeSampler() if distribution == WAN_TRAIN_TIME_DISTRIBUTION else None
    )
    loss_weight = None
    if weight == BSMNTW_TRAIN_TIME_WEIGHT:
        if isinstance(shift, bool) or not isinstance(shift, int):
            raise ValueError(
                f"the BSMNTW train-time weight needs one integer shift, got {shift!r}"
            )
        loss_weight = BsmntwTrainTimeWeight(float(shift))
    for flow in flows:
        if sampler is not None:
            flow.train_time_sampler = sampler
        if loss_weight is not None:
            flow.train_time_weight = loss_weight

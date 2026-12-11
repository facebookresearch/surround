from collections.abc import Iterable

import torch


def select_batch_owner_rank(
    iteration: int, cp_size: int | None, *, validation: bool
) -> int:
    return 0 if validation or cp_size is None else iteration % cp_size


def use_ema_for_validation(model_ema_enabled: bool, validation_use_ema: bool) -> bool:
    return model_ema_enabled and validation_use_ema


def snapshot_training_modes(
    model: torch.nn.Module,
) -> tuple[tuple[torch.nn.Module, bool], ...]:
    return tuple((module, module.training) for module in model.modules())


def restore_training_modes(
    training_modes: Iterable[tuple[torch.nn.Module, bool]],
) -> None:
    for module, was_training in training_modes:
        module.training = was_training

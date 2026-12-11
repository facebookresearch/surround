import unittest

import torch

from cosmos_framework.trainer.training_mode import (
    restore_training_modes,
    select_batch_owner_rank,
    snapshot_training_modes,
    use_ema_for_validation,
)


class ValidationModeTest(unittest.TestCase):
    def test_batch_owner_does_not_require_a_context_parallel_mesh(self) -> None:
        self.assertEqual(select_batch_owner_rank(3, None, validation=False), 0)
        self.assertEqual(select_batch_owner_rank(3, 2, validation=False), 1)

    def test_validation_can_disable_ema_without_disabling_training_ema(self) -> None:
        self.assertFalse(use_ema_for_validation(True, False))
        self.assertTrue(use_ema_for_validation(True, True))

    def test_restores_mixed_module_training_modes_after_validation(self) -> None:
        model = torch.nn.Sequential(
            torch.nn.Linear(1, 1),
            torch.nn.Sequential(torch.nn.Linear(1, 1)),
        )
        model.train()
        model[0].eval()
        model[1][0].eval()
        training_modes = snapshot_training_modes(model)

        model.eval()
        self.assertFalse(any(module.training for module in model.modules()))
        restore_training_modes(training_modes)

        self.assertEqual(
            tuple(module.training for module in model.modules()),
            (True, False, True, False),
        )

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Flash Attention v4 (flash4) backend: CuTe DSL kernels from ``flash_attn.cute``.
"""

from functools import cache
from importlib.util import find_spec

import torch

from cosmos_framework.model.attention.utils.safe_ops import log


def flash4_supported() -> bool:
    """
    Returns whether Flash Attention v4 can be used in this environment.

    Only locates the packages: importing ``flash_attn.cute`` loads the CuTe DSL compiler, so it is
    deferred to the first kernel launch and never happens on hosts that select another backend.
    """
    if not torch.cuda.is_available():
        log.debug("Flash Attention v4 is not supported because PyTorch did not detect CUDA runtime.")
        return False

    try:
        found = find_spec("flash_attn.cute") is not None and find_spec("cutlass") is not None
    except (ImportError, OSError, RuntimeError) as e:
        log.debug(f"Flash Attention v4 is not supported because locating its packages failed: {e}")
        return False

    if not found:
        log.debug("Flash Attention v4 is not supported because 'flash_attn.cute' or 'cutlass' was not found.")
    return found


@cache
def flash4_kernels_available() -> bool:
    """
    Imports the FA4 entry points, once, the first time a supported GPU asks for them. Locating the packages does not
    prove they load; a broken install must send packed attention to the fallback backend instead of failing at launch.
    """
    try:
        from flash_attn.cute.interface import _flash_attn_bwd, _flash_attn_fwd  # noqa: F401
    except (ImportError, OSError, RuntimeError) as e:
        log.warning(f"Flash Attention v4 is unavailable, so packed attention falls back: {e!r}")
        return False
    return True


FLASH4_SUPPORTED = flash4_supported()

# functions imports checks, which reads FLASH4_SUPPORTED, so import it only after the flag exists.
from cosmos_framework.model.attention.flash4.functions import flash4_attention

__all__ = ["flash4_attention", "FLASH4_SUPPORTED"]

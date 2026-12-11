# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

MSLK Backend: the CUTLASS Blackwell FMHA kernels shipped in MSLK (https://github.com/meta-pytorch/MSLK).

On data-center Blackwell (sm100, sm103) the cuDNN backend does not accept sequence-packed (varlen) inputs. When MSLK
is installed, this backend runs those calls on its native Blackwell kernels.
"""

import torch

from cosmos_framework.model.attention.utils.safe_ops import log

MSLK_ARCH_TAGS = (100, 103)
MSLK_NATIVE_OPS = ("fmha_fwd", "fmha_bwd")


def mslk_supported() -> bool:
    """
    Returns whether the MSLK Blackwell FMHA backend is usable in this process.
    Requirements are:
        * a data-center Blackwell GPU (compute capability 10.0 or 10.3) visible to PyTorch;
        * the MSLK Blackwell attention package importable, with its native ops (`MSLK_NATIVE_OPS` under
          `torch.ops.mslk`) registered.

    The device check comes first so that hosts without Blackwell GPUs never load the MSLK CUDA library.
    """
    if not torch.cuda.is_available():
        log.debug("MSLK Attention is not supported because PyTorch did not detect CUDA runtime.")
        return False

    major, minor = torch.cuda.get_device_capability()
    if major * 10 + minor not in MSLK_ARCH_TAGS:
        log.debug(f"MSLK Attention is not supported on compute capability {major}.{minor}.")
        return False

    # Warn rather than debug-log: on these GPUs, losing MSLK sends packed attention to a much slower fallback kernel.
    try:
        import mslk.attention.cutlass_blackwell_fmha  # noqa: F401
    except Exception as e:
        log.warning(f"MSLK Attention is unavailable on this Blackwell GPU, so packed attention falls back: {e!r}")
        return False

    # The package imports without its native library: Python-only MSLK builds skip loading it, and a failed load is
    # only logged.
    missing_ops = [op for op in MSLK_NATIVE_OPS if not hasattr(torch.ops.mslk, op)]
    if missing_ops:
        log.warning(
            "MSLK Attention is unavailable on this Blackwell GPU, so packed attention falls back: native ops "
            f"{missing_ops} are not registered."
        )
        return False

    return True


MSLK_SUPPORTED = mslk_supported()

if MSLK_SUPPORTED:
    from cosmos_framework.model.attention.mslk.functions import mslk_attention

else:
    from cosmos_framework.model.attention.mslk.stubs import mslk_attention

__all__ = ["mslk_attention", "MSLK_ARCH_TAGS", "MSLK_NATIVE_OPS", "MSLK_SUPPORTED"]

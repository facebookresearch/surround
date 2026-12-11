# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

MSLK Backend: metadata
Always safe to import (as long as torch is available.)
"""

import torch

from cosmos_framework.model.attention.mslk import MSLK_ARCH_TAGS
from cosmos_framework.model.attention.utils.safe_ops import log

# Head dims instantiated by MSLK's CUTLASS Blackwell FMHA kernels.
MSLK_HEAD_DIMS = (64, 128)

# MSLK's Blackwell FMHA backward kernel rejects fewer query tokens than this.
MSLK_MIN_BACKWARD_QUERY_TOKENS = 8


def get_fwd_dtypes(arch_tag: int) -> list[torch.dtype]:
    """
    Returns data type choices for forward pass according to arch tag (attention.utils.get_arch_tag).

    Parameters:
        arch_tag (int): Arch tag for the current CUDA device. Example: 100 for B200, 103 for GB300.

    Returns:
        data_type_choices (list): a list of PyTorch data types. Empty if device is not supported.

    """
    if arch_tag not in MSLK_ARCH_TAGS:
        log.debug("MSLK Attention only supports compute capability 10.0 and 10.3 (data-center Blackwell).")
        return []

    return [torch.float16, torch.bfloat16]


def get_bwd_dtypes(arch_tag: int) -> list[torch.dtype]:
    """
    Returns data type choices for backward pass according to arch tag (attention.utils.get_arch_tag).

    Parameters:
        arch_tag (int): Arch tag for the current CUDA device. Example: 100 for B200, 103 for GB300.

    Returns:
        data_type_choices (list): a list of PyTorch data types. Empty if device is not supported.

    """
    return get_fwd_dtypes(arch_tag)

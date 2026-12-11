# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the FAIR Noncommercial Research License found in the
# LICENSE file in the root directory of the Surround repository, not under the OpenMDW license
# of the Cosmos framework around it.

"""
Imaginaire4 Attention Subpackage:
Unified implementation for all Attention implementations.

MSLK Backend: intermediate API stubs
Always safe to import (as long as torch is available.)
"""

from torch import Tensor

from cosmos_framework.model.attention.masks import CausalType


def mslk_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    is_causal: bool = False,
    causal_type: CausalType | None = None,
    scale: float | None = None,
    cumulative_seqlen_Q: Tensor | None = None,
    cumulative_seqlen_KV: Tensor | None = None,
    max_seqlen_Q: int | None = None,
    max_seqlen_KV: int | None = None,
    return_lse: bool = False,
    backend_kwargs: dict | None = None,
    deterministic: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    raise RuntimeError(
        "Tried to run MSLK Attention, but it is not supported / available. "
        "Try running with debug logs enabled to see why."
    )

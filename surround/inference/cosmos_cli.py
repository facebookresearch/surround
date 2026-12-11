# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Shared argument parsing and engine delegation for Cosmos inference modes."""

from __future__ import annotations

import contextlib
import sys
from collections.abc import Iterator, Sequence
from typing import TypeVar

import pydantic
import tyro
from cosmos_framework.inference.common.args import tyro_cli
from cosmos_framework.scripts.inference import (
    inference,
    InferenceArgs as CosmosInferenceArgs,
)


_InferenceArgsT = TypeVar("_InferenceArgsT", bound=pydantic.BaseModel)


@contextlib.contextmanager
def _arguments(arguments: Sequence[str]) -> Iterator[None]:
    original_argv = sys.argv
    sys.argv = [original_argv[0], *arguments]
    try:
        yield
    finally:
        sys.argv = original_argv


def parse_arguments(
    arguments: Sequence[str],
    args_type: type[_InferenceArgsT],
    *,
    description: str,
) -> _InferenceArgsT:
    """Parse the stock flat Cosmos CLI into a mode-specific setup type."""
    with _arguments(arguments):
        return tyro_cli(
            args_type,
            description=description,
            config=(
                tyro.conf.OmitArgPrefixes,
                tyro.conf.CascadeSubcommandArgs,
                tyro.conf.OmitSubcommandPrefixes,
            ),
        )


def run_inference(args: CosmosInferenceArgs) -> None:
    """Delegate execution to the unmodified Cosmos inference engine."""
    inference(args)

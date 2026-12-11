# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Run Surround inference for a request file with a released checkpoint.

    python -m surround.inference.cli -i request.jsonl -o outputs \\
        --checkpoint-path checkpoints/surround-bidir-960 \\
        --config-file checkpoints/surround-bidir-960/config.json \\
        --parallelism-preset latency --max-num-seqs 1 \\
        --no-guardrails --no-use-torch-compile --no-use-ema-weights

Options other than the four paths go to the Cosmos inference engine. ``surround.generate``
writes the request and runs this for you.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

# Expandable segments cut CUDA memory fragmentation, which lets the 1440p checkpoints fit on 96 GB GPUs; they change
# how memory is allocated, not the results. Set before PyTorch initialises CUDA; an explicit setting wins.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

from surround.inference.checkpoint_contract import point_cloud_config
from surround.tools.validate_inference_outputs import validate_outputs


@dataclass(frozen=True)
class Invocation:
    input_path: Path
    output_dir: Path
    checkpoint_path: Path
    config_file: Path
    forwarded_arguments: tuple[str, ...]


def _exactly_one(values: list[Path] | None, flag: str) -> Path:
    if values is None or len(values) != 1:
        raise ValueError(f"{flag} must be supplied exactly once")
    return values[0].expanduser().resolve()


def parse_invocation(arguments: Sequence[str]) -> Invocation:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("-i", "--input-path", action="append", type=Path)
    parser.add_argument("-o", "--output-dir", action="append", type=Path)
    parser.add_argument("--checkpoint-path", action="append", type=Path)
    parser.add_argument("--config-file", action="append", type=Path)
    parsed, remaining = parser.parse_known_args(arguments)
    return Invocation(
        input_path=_exactly_one(parsed.input_path, "--input-path"),
        output_dir=_exactly_one(parsed.output_dir, "--output-dir"),
        checkpoint_path=_exactly_one(parsed.checkpoint_path, "--checkpoint-path"),
        config_file=_exactly_one(parsed.config_file, "--config-file"),
        forwarded_arguments=tuple(remaining),
    )


def _validate_paths(invocation: Invocation) -> None:
    if not invocation.input_path.is_file():
        raise ValueError(f"inference input does not exist: {invocation.input_path}")
    if not invocation.config_file.is_file():
        raise ValueError(f"checkpoint config does not exist: {invocation.config_file}")
    if not any(invocation.checkpoint_path.glob("*.safetensors")):
        raise ValueError(f"{invocation.checkpoint_path} holds no safetensors weights")


def _engine_arguments(invocation: Invocation, config_file: Path) -> list[str]:
    return [
        "-i",
        str(invocation.input_path),
        "-o",
        str(invocation.output_dir),
        "--checkpoint-path",
        str(invocation.checkpoint_path),
        "--config-file",
        str(config_file),
        *invocation.forwarded_arguments,
    ]


def _is_rank_zero() -> bool:
    rank = os.environ.get("RANK", "0")
    try:
        return int(rank) == 0
    except ValueError as error:
        raise ValueError(f"RANK must be an integer, got {rank!r}") from error


def run(arguments: Sequence[str]) -> None:
    invocation = parse_invocation(arguments)
    _validate_paths(invocation)
    from surround.inference import point_cloud

    with point_cloud_config(invocation.config_file) as config_file:
        point_cloud.run(_engine_arguments(invocation, config_file))
    if _is_rank_zero():
        validate_outputs(invocation.input_path, invocation.output_dir)


def main() -> None:
    run(sys.argv[1:])


if __name__ == "__main__":
    main()

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate that every requested camera-inference sample produced a video."""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path
from typing import Any



_ACTION_MODEL_MODES = frozenset({"forward_dynamics", "inverse_dynamics", "policy"})
_FPS_RELATIVE_TOLERANCE = 1e-3
_MEDIA_COMMAND_TIMEOUT_S = 120


@dataclass(frozen=True)
class _VideoProbe:
    codec: str
    pixel_format: str
    frame_count: int
    fps: float
    width: int
    height: int
    duration: float | None


@dataclass(frozen=True)
class _ExpectedMediaContract:
    frame_count: int | None
    fps: float | None
    width: int | None
    height: int | None


def _sample_name(value: object, index: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"inference sample {index} name must be a string")
    if not value.strip():
        raise ValueError(f"inference sample {index} name must be non-empty")
    if value != value.strip():
        raise ValueError(
            f"inference sample {index} name must not have surrounding whitespace"
        )
    path = Path(value)
    if path.is_absolute() or path.name != value or value in {".", ".."}:
        raise ValueError(
            f"inference sample {index} name must be one relative path component"
        )
    return value


def _load_samples(input_file: Path) -> list[object]:
    suffix = input_file.suffix.lower()
    if suffix == ".jsonl":
        samples = []
        for line_number, line in enumerate(input_file.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON in {input_file} at line {line_number}: {error.msg}"
                ) from error
        return samples
    if suffix == ".json":
        try:
            return [json.loads(input_file.read_text())]
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON in {input_file}: {error.msg}") from error
    raise ValueError(f"unsupported inference input: {input_file}")


def _sample_names(input_file: Path) -> list[str]:
    samples = _load_samples(input_file)
    is_jsonl = input_file.suffix.lower() == ".jsonl"

    names = []
    for index, sample in enumerate(samples):
        if not isinstance(sample, Mapping):
            raise ValueError(f"inference sample {index} must be a JSON object")
        default_name = f"{input_file.stem}_{index}" if is_jsonl else input_file.stem
        requested_name = sample.get("name")
        names.append(
            _sample_name(
                default_name if requested_name is None else requested_name, index
            )
        )
    if not names:
        raise ValueError("inference input contains no samples")
    if len(names) != len(set(names)):
        raise ValueError("inference sample names must be unique")
    return names


def _media_executable(name: str) -> str:
    """``IMAGEIO_FFMPEG_EXE`` itself for ``ffmpeg``, its sibling for ``ffprobe``."""
    configured = os.environ.get("IMAGEIO_FFMPEG_EXE")
    if not configured:
        return name
    return configured if name == "ffmpeg" else str(Path(configured).with_name(name))


def _run_media_command(executable: str, cmd_args: list[str], description: str) -> str:
    try:
        # A list of arguments and no shell: nothing in them is interpreted.
        result = subprocess.run(
            [executable, *cmd_args],
            check=False,
            capture_output=True,
            text=True,
            timeout=_MEDIA_COMMAND_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(
            f"{description} timed out after {_MEDIA_COMMAND_TIMEOUT_S} seconds"
        ) from error
    except OSError as error:
        raise RuntimeError(f"could not run {description}: {error}") from error
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{description} failed: {detail or 'unknown error'}")
    return result.stdout


def _positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError(f"missing or invalid {name}: {value!r}")
    try:
        parsed = Decimal(str(value))
    except (InvalidOperation, ValueError) as error:
        raise ValueError(f"missing or invalid {name}: {value!r}") from error
    if not parsed.is_finite() or parsed < 1 or parsed != parsed.to_integral_value():
        raise ValueError(f"missing or invalid {name}: {value!r}")
    return int(parsed)


def _positive_float(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (float, int, str)):
        raise ValueError(f"missing or invalid {name}: {value!r}")
    try:
        parsed = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"missing or invalid {name}: {value!r}") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"missing or invalid {name}: {value!r}")
    return parsed


def _required_string(value: object, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"missing or invalid {name}: {value!r}")
    return value


def _single_video_stream(payload: dict[str, Any]) -> dict[str, Any]:
    streams = payload.get("streams")
    if not isinstance(streams, list):
        raise RuntimeError("ffprobe returned invalid stream metadata")
    video_streams = []
    for stream in streams:
        if not isinstance(stream, dict):
            raise RuntimeError("ffprobe returned invalid stream metadata")
        if stream.get("codec_type") == "video":
            video_streams.append(stream)
    if len(video_streams) != 1:
        raise RuntimeError("ffprobe expected exactly one video stream")
    return video_streams[0]


def _probe_video(video_file: Path) -> _VideoProbe:
    output = _run_media_command(
        _media_executable("ffprobe"),
        [
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,nb_read_frames,duration:format=duration",
            "-of",
            "json",
            str(video_file),
        ],
        "ffprobe",
    )
    try:
        payload = json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"invalid ffprobe output: {error}") from error
    if not isinstance(payload, dict):
        raise RuntimeError("invalid ffprobe output: expected a JSON object")
    stream = _single_video_stream(payload)
    format_data = payload.get("format")
    if format_data is not None and not isinstance(format_data, dict):
        raise RuntimeError("ffprobe returned invalid container metadata")
    container_duration = (
        format_data.get("duration") if isinstance(format_data, dict) else None
    )
    duration = _optional_duration(container_duration)
    if duration is None:
        duration = _optional_duration(stream.get("duration"))
    try:
        return _VideoProbe(
            codec=_required_string(stream.get("codec_name"), "video codec"),
            pixel_format=_required_string(stream.get("pix_fmt"), "video pixel format"),
            frame_count=_positive_int(
                stream.get("nb_read_frames"), "decoded frame count"
            ),
            fps=_frame_rate(stream.get("avg_frame_rate")),
            width=_positive_int(stream.get("width"), "video width"),
            height=_positive_int(stream.get("height"), "video height"),
            duration=duration,
        )
    except ValueError as error:
        raise RuntimeError(f"invalid media contract metadata: {error}") from error


def _frame_rate(value: object) -> float:
    try:
        parsed = float(Fraction(str(value)))
    except (ArithmeticError, ValueError) as error:
        raise ValueError(f"missing or invalid average frame rate: {value!r}") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"missing or invalid average frame rate: {value!r}")
    return parsed


def _expected_dimensions(
    sample_args: dict[str, Any],
) -> tuple[int | None, int | None]:
    extra = sample_args.get("extra")
    if extra is None:
        return None, None
    if not isinstance(extra, dict):
        raise ValueError("args.extra must be a mapping")

    def optional_dimension(key: str) -> int | None:
        value = extra.get(key)
        if value is None:
            return None
        return _positive_int(value, f"args.extra.{key}")

    return optional_dimension("expected_width"), optional_dimension("expected_height")


def _expected_frame_count(sample_args: dict[str, Any]) -> int | None:
    model_mode = sample_args.get("model_mode")
    if model_mode is not None and not isinstance(model_mode, str):
        raise ValueError(f"invalid args.model_mode: {model_mode!r}")
    if model_mode in _ACTION_MODEL_MODES:
        if "action_chunk_size" not in sample_args:
            raise ValueError(
                "missing args.action_chunk_size for action mode; "
                "args.num_frames does not describe Action output length"
            )
        action_chunk_size = _positive_int(
            sample_args["action_chunk_size"],
            "args.action_chunk_size",
        )
        return action_chunk_size + 1
    num_frames = sample_args.get("num_frames")
    if num_frames is None:
        return None
    return _positive_int(num_frames, "args.num_frames")


def _expected_fps(sample_args: dict[str, Any]) -> float | None:
    fps = sample_args.get("fps")
    if fps is None:
        return None
    return _positive_float(fps, "args.fps")


def _optional_duration(value: object) -> float | None:
    if value is None or (
        isinstance(value, str) and value.strip().upper() in {"", "N/A"}
    ):
        return None
    try:
        return _positive_float(value, "video duration")
    except ValueError:
        return None


def _expected_media_contract(
    sample_args: dict[str, Any],
) -> _ExpectedMediaContract:
    expected_width, expected_height = _expected_dimensions(sample_args)
    return _ExpectedMediaContract(
        frame_count=_expected_frame_count(sample_args),
        fps=_expected_fps(sample_args),
        width=expected_width,
        height=expected_height,
    )


def _contract_comparison_mismatches(
    probe: _VideoProbe, expected: _ExpectedMediaContract
) -> list[str]:
    frame_mismatch = expected.frame_count is not None and (
        probe.frame_count != expected.frame_count
    )
    fps_mismatch = expected.fps is not None and not math.isclose(
        probe.fps,
        expected.fps,
        rel_tol=_FPS_RELATIVE_TOLERANCE,
        abs_tol=1e-6,
    )
    expected_duration = None
    duration_mismatch = False
    if expected.frame_count is not None and expected.fps is not None:
        expected_duration = expected.frame_count / expected.fps
        if probe.duration is not None and not frame_mismatch and not fps_mismatch:
            duration_tolerance = max(1e-3, 1.0 / expected.fps)
            duration_mismatch = (
                abs(probe.duration - expected_duration) > duration_tolerance
            )
    checks = [
        (
            probe.codec != "h264",
            f"codec={probe.codec!r}, expected 'h264'",
        ),
        (
            probe.pixel_format != "yuv420p",
            f"pixel format={probe.pixel_format!r}, expected 'yuv420p'",
        ),
        (
            frame_mismatch,
            f"frames={probe.frame_count}, expected {expected.frame_count}",
        ),
        (
            fps_mismatch,
            f"fps={probe.fps}, expected {expected.fps}",
        ),
        (
            expected.width is not None and probe.width != expected.width,
            f"width={probe.width}, expected {expected.width}",
        ),
        (
            expected.height is not None and probe.height != expected.height,
            f"height={probe.height}, expected {expected.height}",
        ),
        (
            duration_mismatch,
            f"duration={probe.duration}, expected {expected_duration}",
        ),
    ]
    return [message for mismatch, message in checks if mismatch]


def _validate_media_contract(probe: _VideoProbe, sample_args: dict[str, Any]) -> None:
    try:
        expected = _expected_media_contract(sample_args)
    except ValueError as error:
        raise RuntimeError(f"invalid media contract metadata: {error}") from error
    mismatches = _contract_comparison_mismatches(probe, expected)
    if mismatches:
        raise RuntimeError("media contract mismatch: " + "; ".join(mismatches))


def _validate_video(video_file: Path, sample_args: dict[str, Any]) -> None:
    # ffprobe's counted frames establish the media contract; the separate xerror pass
    # is required because valid-looking metadata does not prove every frame decodes.
    _validate_media_contract(_probe_video(video_file), sample_args)

    _run_media_command(
        _media_executable("ffmpeg"),
        [
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            str(video_file),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        "ffmpeg full decode",
    )


def _sample_failure(name: str, output_dir: Path) -> str | None:
    sample_dir = output_dir / name
    result_file = sample_dir / "sample_outputs.json"
    video_file = sample_dir / "vision.mp4"
    if not result_file.is_file():
        return f"{name}: missing sample_outputs.json"

    try:
        result = json.loads(result_file.read_text())
        if not isinstance(result, dict):
            raise ValueError("expected a JSON object")
    except (json.JSONDecodeError, ValueError) as error:
        return f"{name}: invalid sample_outputs.json: {error}"

    if result.get("status") != "success":
        return (
            f"{name}: {result.get('status', 'unknown status')}: "
            f"{result.get('message') or ''}"
        ).rstrip()
    if not video_file.is_file() or video_file.stat().st_size == 0:
        return f"{name}: missing or empty vision.mp4"
    if "args" not in result:
        return f"{name}: missing sample args"
    sample_args = result["args"]
    if not isinstance(sample_args, dict):
        return f"{name}: invalid sample args: expected a mapping"
    try:
        _validate_video(video_file, sample_args)
    except (RuntimeError, ValueError) as error:
        return f"{name}: {error}"
    return None


def validate_outputs(input_file: Path, output_dir: Path) -> int:
    """Raise when an input sample lacks a successful, valid video."""
    names = _sample_names(input_file)
    failures = []
    for name in names:
        failure = _sample_failure(name, output_dir)
        if failure is not None:
            failures.append(failure)

    if failures:
        details = "\n".join(f"  {failure}" for failure in failures)
        raise RuntimeError(
            f"inference failed for {len(failures)} of {len(names)} samples:\n{details}"
        )
    return len(names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_file", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    count = validate_outputs(args.input_file, args.output_dir)
    print(f"Validated {count} inference outputs")


if __name__ == "__main__":
    main()

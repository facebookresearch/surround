# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Validate structured captions for native Cosmos text conditioning."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, NoReturn

from cosmos_framework.data.generator.action.json_formatter import (
    ActionPromptJsonFormatter,
)
from cosmos_framework.inference.structured_caption import (
    caption_json_to_prompt,
    StructuredCaption,
)


_PROMPT_MUTATION_OPTIONS = (
    "format_prompt_as_json",
    "append_viewpoint_info",
    "append_duration_fps_timestamps",
    "append_resolution_info",
    "append_idle_frames",
)


def native_caption_transform_kwargs(
    transform_kwargs: Mapping[str, Any],
    *,
    native_structured_captions: bool,
) -> dict[str, Any]:
    """Disable legacy prompt mutation for an already-serialized native caption."""
    result = dict(transform_kwargs)
    if not native_structured_captions:
        return result
    conflicting = tuple(name for name in _PROMPT_MUTATION_OPTIONS if result.get(name))
    if conflicting:
        raise ValueError(
            "native structured captions cannot enable prompt mutation: "
            f"{', '.join(conflicting)}"
        )
    result.update(dict.fromkeys(_PROMPT_MUTATION_OPTIONS, False))
    return result


def _reject_duplicate_json_keys(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_nonstandard_json_constant(value: str) -> NoReturn:
    raise ValueError(
        f"structured caption contains non-standard JSON constant {value!r}"
    )


def _parse_caption_value(value: str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            parsed = json.loads(
                value,
                object_pairs_hook=_reject_duplicate_json_keys,
                parse_constant=_reject_nonstandard_json_constant,
            )
        except json.JSONDecodeError as error:
            raise ValueError(
                "published structured caption is not valid JSON"
            ) from error
    elif isinstance(value, Mapping):
        parsed = dict(value)
    else:
        raise ValueError(
            "published structured caption value must be a JSON string or mapping"
        )
    try:
        json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "published structured caption must contain only JSON-serializable "
            "finite values"
        ) from error
    if not isinstance(parsed, dict):
        raise ValueError("published structured caption must contain one JSON object")
    return parsed


def _drop_unreliable_signage_timing(caption: dict[str, Any]) -> None:
    """Remove the one timing field not repaired in the published partition."""
    retained = []
    for item in caption.get("text_and_signage_elements", []):
        item.pop("spatial_temporal", None)
        if item:
            retained.append(item)
    if retained:
        caption["text_and_signage_elements"] = retained
    else:
        caption.pop("text_and_signage_elements", None)


class PublishedCaptionResolutionFormatter(ActionPromptJsonFormatter):
    """Align a native caption's spatial fields with the transformed video.

    The empty string is the only supported uncaptioned sentinel. Missing,
    whitespace-only, plain-text, and otherwise malformed values are contract
    violations for a dataset that declared native structured captions.
    """

    def __call__(self, data_dict: dict) -> dict:
        caption = data_dict.get(self.caption_key)
        if caption == "":
            return data_dict
        if not isinstance(caption, (str, Mapping)):
            raise ValueError(
                "published structured caption must be a JSON string or mapping"
            )

        parsed = _parse_caption_value(caption)
        height, width = self._get_resolution(data_dict)
        parsed["resolution"] = {"H": height, "W": width}
        parsed["aspect_ratio"] = self._get_aspect_ratio(width, height)
        data_dict[self.caption_key] = caption_json_to_prompt(parsed)
        return data_dict


def parse_published_caption(value: str | Mapping[str, Any]) -> dict[str, Any]:
    """Parse and structurally validate one published native Cosmos caption."""
    model = StructuredCaption.model_validate(
        _parse_caption_value(value),
        strict=True,
    )
    normalized = model.model_dump(exclude_none=True, mode="json")
    temporal_caption = normalized.get("temporal_caption")
    if not isinstance(temporal_caption, str) or not temporal_caption.strip():
        raise ValueError(
            "published structured caption requires a non-empty temporal_caption"
        )
    normalized["temporal_caption"] = temporal_caption.strip()
    _drop_unreliable_signage_timing(normalized)
    return normalized


def published_caption_to_prompt(value: str | Mapping[str, Any]) -> str:
    """Return canonical model-input bytes for a published structured caption."""
    return caption_json_to_prompt(parse_published_caption(value))

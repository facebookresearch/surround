# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Read a released Surround checkpoint's config and prepare it for inference."""

from __future__ import annotations

import copy
import math
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import yaml

from surround.inference import pins


_POINT_CLOUD_TARGET: str = (
    "surround.point_cloud_conditioning.model.PointCloudOmniMoTModel"
)

_POINT_CLOUD_AUTOREGRESSIVE_TARGET: str = (
    "surround.point_cloud_conditioning.autoregressive.PointCloudAutoregressiveModel"
)

_POINT_CLOUD_TARGETS: frozenset[str] = frozenset(
    {_POINT_CLOUD_TARGET, _POINT_CLOUD_AUTOREGRESSIVE_TARGET}
)

# Configs saved before Cosmos renamed its MoT config class.
_LEGACY_TARGETS: dict[str, str] = {
    "cosmos_framework.model.generator.mot.unified_mot._MoTConfigBase.from_json_file": (
        "cosmos_framework.model.generator.mot.unified_mot.Qwen3VLMoTConfig.from_json_file"
    ),
}

@dataclass(frozen=True)
class PointCloudContract:
    """Training choices point-cloud inference repeats. A checkpoint from before a choice
    existed reads as trained without it."""

    erp_caption_suffix: bool = False
    # The model's single ERP switch: inference resizes renders across the seam as the reader
    # did, and the model wraps it in the VAE on its own.
    circular_erp: bool = False
    refuse_upscaling: bool = False

def _mapping(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict) or any(
        not isinstance(key, str) for key in value.keys()
    ):
        raise ValueError(f"checkpoint config {label} must be a mapping")
    return cast(dict[str, object], value)

def _load_document(config_file: Path) -> dict[str, object]:
    try:
        document = yaml.safe_load(config_file.read_text())
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(
            f"cannot read checkpoint config {config_file}: {error}"
        ) from error
    return _mapping(document, "root")

def _model_parts(
    document: dict[str, object], config_file: Path
) -> tuple[dict[str, object], dict[str, object], str]:
    model = _mapping(document.get("model"), "model")
    model_config = _mapping(model.get("config"), "model.config")
    target = model.get("_target_")
    if not isinstance(target, str):
        raise ValueError(f"checkpoint config has no model target: {config_file}")
    return model, model_config, target

def _active_dataset_entries(
    document: dict[str, object], config_file: Path
) -> tuple[str, list[tuple[str, dict[str, object]]]]:
    dataloader = _mapping(document.get("dataloader_train"), "dataloader_train")
    dataset_name = dataloader.get("dataset_name")
    if not isinstance(dataset_name, str):
        raise ValueError(f"checkpoint config has no dataset name: {config_file}")
    inner = _mapping(dataloader.get("dataloader"), "dataloader_train.dataloader")
    datasets = _mapping(inner.get("datasets"), "dataloader_train.dataloader.datasets")

    active: list[tuple[str, dict[str, object]]] = []
    for name, value in datasets.items():
        entry = _mapping(value, f"dataset {name!r}")
        ratio = entry.get("ratio", 1)
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not math.isfinite(float(ratio))
        ):
            raise ValueError(f"dataset {name!r} has invalid ratio {ratio!r}")
        if float(ratio) <= 0:
            continue
        active.append(
            (name, _mapping(entry.get("dataset"), f"dataset {name!r} config"))
        )
    if not active:
        raise ValueError(
            f"checkpoint config has no active datasets: {config_file}"
        )
    return dataset_name, active

def _migrate_targets(value: object) -> None:
    if isinstance(value, dict):
        target = value.get("_target_")
        if isinstance(target, str):
            value["_target_"] = _LEGACY_TARGETS.get(target, target)
        for child in value.values():
            _migrate_targets(child)
    elif isinstance(value, list):
        for child in value:
            _migrate_targets(child)

@contextmanager
def _runtime_config(
    config_file: Path, runtime: dict[str, object], changed: bool
) -> Iterator[Path]:
    if not changed:
        yield config_file
        return

    with tempfile.TemporaryDirectory(prefix="surround-config-") as directory:
        runtime_path = Path(directory) / "config.yaml"
        runtime_path.write_text(yaml.safe_dump(runtime, sort_keys=False))
        yield runtime_path

def _point_cloud_document(config_file: Path) -> dict[str, object]:
    document = _load_document(config_file)
    _, _, target = _model_parts(document, config_file)
    if target not in _POINT_CLOUD_TARGETS:
        raise ValueError(
            f"unsupported point-cloud model target {target!r}: {config_file}"
        )
    return document

def _point_cloud_dataset_flag(
    datasets: list[tuple[str, dict[str, object]]], name: str, config_file: Path
) -> bool:
    values = [dataset.get(name, False) for _, dataset in datasets]
    flags = [value for value in values if isinstance(value, bool)]
    if len(flags) != len(values):
        raise ValueError(f"{name} must be boolean: {config_file}")
    if len(set(flags)) != 1:
        raise ValueError(f"point-cloud datasets disagree on {name}: {config_file}")
    return flags[0]

def is_autoregressive_point_cloud_checkpoint(config_file: Path) -> bool:
    """Whether a point-cloud checkpoint generates block by block (else bidirectionally)."""
    _, _, target = _model_parts(_point_cloud_document(config_file), config_file)
    return target == _POINT_CLOUD_AUTOREGRESSIVE_TARGET

def inspect_point_cloud_checkpoint_config(config_file: Path) -> PointCloudContract:
    """The training choices a point-cloud checkpoint's inference must repeat."""
    document = _point_cloud_document(config_file)
    model, _, _ = _model_parts(document, config_file)
    circular_erp = model.get("circular_erp", False)
    if not isinstance(circular_erp, bool):
        raise ValueError(f"model circular_erp must be boolean: {config_file}")
    _, datasets = _active_dataset_entries(document, config_file)
    return PointCloudContract(
        erp_caption_suffix=_point_cloud_dataset_flag(
            datasets, "erp_caption_suffix", config_file
        ),
        circular_erp=circular_erp,
        refuse_upscaling=_point_cloud_dataset_flag(
            datasets, "refuse_upscaling", config_file
        ),
    )

def _resolve_vae_path(document: dict[str, object], config_file: Path) -> None:
    """A relative ``vae_path`` names a file next to the config, as in a released checkpoint."""
    model = document.get("model")
    config = model.get("config") if isinstance(model, dict) else None
    tokenizer = config.get("tokenizer") if isinstance(config, dict) else None
    vae_path = tokenizer.get("vae_path") if isinstance(tokenizer, dict) else None
    if not isinstance(vae_path, str) or not vae_path or "://" in vae_path:
        return
    if Path(vae_path).is_absolute():
        return
    resolved = (config_file.parent / vae_path).resolve()
    if not resolved.is_file():
        if Path(vae_path).name != pins.VAE_FILENAME:
            raise ValueError(
                f"{config_file} names the VAE {vae_path!r}, which is not next to it at {resolved}"
            )
        from huggingface_hub import hf_hub_download

        resolved = Path(
            hf_hub_download(pins.VAE_REPO, pins.VAE_FILENAME, revision=pins.VAE_REVISION)
        )
    assert isinstance(tokenizer, dict)
    tokenizer["vae_path"] = str(resolved)

_QWEN_TOKENIZER_TARGET = (
    "cosmos_framework.configs.base.defaults.reasoner.create_qwen2_tokenizer_with_download"
)

def _pin_tokenizer_revision(document: dict[str, object]) -> None:
    """Load a Hub text tokenizer at the commit the released checkpoints were validated with."""
    model = document.get("model")
    config = model.get("config") if isinstance(model, dict) else None
    vlm_config = config.get("vlm_config") if isinstance(config, dict) else None
    tokenizer = vlm_config.get("tokenizer") if isinstance(vlm_config, dict) else None
    if not isinstance(tokenizer, dict) or tokenizer.get("_target_") != _QWEN_TOKENIZER_TARGET:
        return
    if tokenizer.get("config_variant") != "hf" or tokenizer.get("revision"):
        return
    revision = pins.TOKENIZER_REVISIONS.get(str(tokenizer.get("pretrained_model_name")))
    if revision is not None:
        tokenizer["revision"] = revision

@contextmanager
def point_cloud_config(config_file: Path) -> Iterator[Path]:
    """Yield a point-cloud checkpoint's config, or a copy with legacy targets migrated, a
    relative VAE path resolved (downloading the VAE when it is not next to the config) and
    the text tokenizer pinned.

    Point-cloud checkpoints have no camera contract; only their model target is checked.
    """
    document = _point_cloud_document(config_file)
    runtime = copy.deepcopy(document)
    _migrate_targets(runtime)
    _resolve_vae_path(runtime, config_file)
    _pin_tokenizer_revision(runtime)
    with _runtime_config(config_file, runtime, runtime != document) as path:
        yield path

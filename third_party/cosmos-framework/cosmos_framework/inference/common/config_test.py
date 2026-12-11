# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import importlib
import importlib.resources
import json
from pathlib import Path
from typing import Type

import attrs
import omegaconf
import pytest
import torch

from cosmos_framework.inference.common.args import DEFAULT_CONFIG_FILE
from cosmos_framework.inference.common.config import (
    _is_type_cls,
    apply_config_replacements,
    config_converter,
    deserialize_config,
    load_config,
    serialize_config,
    structure_config,
    undo_config_replacements,
    unstructure_config,
)
from cosmos_framework.utils.flags import TRAINING
from cosmos_framework.utils.lazy_config import LazyCall as L
from cosmos_framework.utils.lazy_config.registry import convert_target_to_string


def test_is_type():
    assert not _is_type_cls(int)
    assert _is_type_cls(type[int])
    assert _is_type_cls(Type[int])


@attrs.define
class Config:
    tp: type[int]

    list_config: omegaconf.ListConfig

    x: int

    device: torch.device
    dtype: torch.dtype
    layout: torch.layout
    memory_format: torch.memory_format


@attrs.define
class Cls:
    x: int = 5


def test_config_converter():
    def round_trip(obj):
        return config_converter.structure(config_converter.unstructure(obj), type(obj))

    tensor = torch.Tensor([1, 2, 3])
    assert torch.equal(round_trip(tensor), tensor)

    config = Config(
        tp=int,
        list_config=omegaconf.ListConfig(
            [
                omegaconf.OmegaConf.structured(Cls(x=1)),
                L(Cls)(x=2),
            ]
        ),
        x=1,
        device=torch.device("cuda"),
        dtype=torch.float32,
        layout=torch.strided,
        memory_format=torch.preserve_format,
    )

    config_dict = unstructure_config(config)
    assert config_dict == {
        "_type": convert_target_to_string(Config),
        "tp": convert_target_to_string(int),
        "list_config": [
            {
                "_type": convert_target_to_string(Cls),
                "x": 1,
            },
            {
                "_target_": convert_target_to_string(Cls),
                "x": 2,
            },
        ],
        "x": 1,
        "device": "cuda",
        "dtype": "float32",
        "layout": "strided",
        "memory_format": "preserve_format",
    }

    structured_config = attrs.evolve(
        config,
        list_config=omegaconf.ListConfig(
            [
                dict(_type=convert_target_to_string(Cls), x=1),
                dict(_target_=convert_target_to_string(Cls), x=2),
            ]
        ),
    )
    assert structure_config(config_dict, Config) == structured_config

    # Test missing fields are populated with defaults
    for i in range(2):
        del config_dict["list_config"][i]["x"]
        structured_config.list_config[i].x = 5
    assert structure_config(config_dict, Config) == structured_config


@pytest.mark.parametrize(
    ("saved_value", "expected_value"),
    [
        (
            "/checkout/cosmos_framework/model/generator/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json",
            None,
        ),
        (
            "cosmos_framework/model/vfm/vlm/qwen3_vl/configs/Qwen3-VL-32B-Instruct.json",
            None,
        ),
        (
            "cosmos_framework.model.vfm.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface",
            "cosmos_framework.model.generator.tokenizers.wan2pt2_vae_4x16x16.Wan2pt2VAEInterface",
        ),
        (
            "cosmos_framework.configs.base.defaults.vlm.create_vlm_config",
            "cosmos_framework.configs.base.defaults.reasoner.create_vlm_config",
        ),
    ],
)
def test_undo_config_replacements_resolves_checkpoint_config(
    saved_value: str, expected_value: str | None
):
    result = undo_config_replacements(json.dumps({"value": saved_value}))
    resolved_value = omegaconf.OmegaConf.create(result)["value"]
    assert saved_value != resolved_value
    if expected_value is None:
        resolved_path = Path(resolved_value)
        expected_path = importlib.resources.files("cosmos_framework").joinpath(
            "model/generator/reasoner/qwen3_vl/configs", resolved_path.name
        )
        assert resolved_path.is_file()
        assert resolved_path == Path(str(expected_path))
    else:
        assert resolved_value == expected_value


def test_mot_config_resolves_packaged_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from cosmos_framework.model.generator.mot.unified_mot import Qwen3VLMoTConfig

    monkeypatch.chdir(tmp_path)
    relative_path = (
        "cosmos_framework/model/generator/reasoner/qwen3_vl/configs/Qwen3-VL-8B-Instruct.json"
    )
    absolute_path = tmp_path / "cosmos_framework" / "old_checkout" / relative_path
    for json_file in (relative_path, str(absolute_path)):
        config = Qwen3VLMoTConfig.from_json_file(json_file)
        assert config.config_dict


if TRAINING:

    @pytest.mark.parametrize("config_file", sorted(set([DEFAULT_CONFIG_FILE])))
    def test_make_config(config_file: str):
        from cosmos_framework.utils import config_helper

        config_module = importlib.import_module(config_helper.get_config_module(config_file))
        config_module.make_config()

    def test_serialize_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        # vision_sft_nano interpolates the dataset location from ${oc.env:DATASET_PATH};
        # serialization only needs the variable defined, not a real dataset on disk.
        monkeypatch.setenv("DATASET_PATH", "/tmp/dataset")
        config = load_config(
            config_file="cosmos_framework/configs/base/config.py",
            experiment="vision_sft_nano",
        )

        for suffix in [".yaml", ".json"]:
            config_file = tmp_path / f"config{suffix}"
            serialize_config(config, config_file)
            deserialize_config(config_file, type(config))

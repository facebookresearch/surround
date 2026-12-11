# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Inference for the ``point_cloud`` recipe: a clip from input images and a rendered point cloud.

Each request names a point-cloud render (black where no point lands) and the perspective
input images the point cloud was built from. The runner packs them with the training layout
(``point_cloud_sample``): the input images as clean context items, then a fully generated target
that receives the render and its coverage as per-token features. The clip is generated in
the render's projection and aspect ratio, at ``target_height``. Prompts are captioned, and
renders resized, the way the checkpoint's training captioned and resized its clips
(``checkpoint_contract.PointCloudContract``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from cosmos_framework.inference.args import (
    OmniSampleArgs,
    OmniSampleOverrides,
    OmniSetupArgs,
    OmniSetupOverrides,
)
from cosmos_framework.inference.common.args import (
    ResolvedFilePath,
    SampleArgs,
    SampleOverrides,
)
from cosmos_framework.scripts.inference import InferenceArgs as OmniInferenceArgs
from PIL import Image
from typing_extensions import override
from tyro.conf import Suppress
from surround.datasets.point_cloud_sample import (
    append_erp_prompt,
    decode_clip,
    load_view,
    TOKEN_PIXELS,
    view_canvas,
)
from surround.inference.checkpoint_contract import (
    inspect_point_cloud_checkpoint_config,
)
from surround.inference.cosmos_cli import parse_arguments, run_inference
from surround.inference.point_cloud_batch import build_point_cloud_batch


def load_request_view(path: Path, target_height: int) -> torch.Tensor:
    with Image.open(path) as image:
        size = image.size
    return load_view(path, view_canvas(size, target_height))


class PointCloudSampleArgs(OmniSampleArgs):
    point_cloud_render_path: ResolvedFilePath
    view_paths: list[ResolvedFilePath]
    target_height: int
    erp_caption_suffix: bool = False
    circular_erp: bool = False
    refuse_upscaling: bool = False

    @override
    def get_data(self, *, device: str | int = "cpu") -> dict[str, Any]:
        if self.tensors_file is not None or self.pickle_file is not None:
            raise ValueError(
                "point-cloud inputs cannot be combined with tensors_file or pickle_file"
            )
        render, render_fps = decode_clip(
            self.point_cloud_render_path,
            self.num_frames,
            self.target_height,
            circular_resize=self.circular_erp,
            refuse_upscaling=self.refuse_upscaling,
        )
        # As in training, a strided render keeps its source frame rate: it runs at that rate
        # over its stride, and its caption carries that rate rounded, the request's fps.
        stride = max(round(render_fps / self.fps), 1)
        if round(render_fps / stride) != self.fps:
            raise ValueError(
                f"{self.point_cloud_render_path} runs at {render_fps:g} fps, which is not the "
                f"request's {self.fps} fps or a whole multiple of it"
            )
        # An empty prompt stays empty, like the captions training drops.
        prompt = self.prompt
        if self.erp_caption_suffix and prompt.strip():
            prompt = append_erp_prompt(prompt)
        return build_point_cloud_batch(
            views=[
                load_request_view(path, self.target_height) for path in self.view_paths
            ],
            render=render,
            prompt=prompt,
            negative_prompt=self.negative_prompt,
            fps=self.fps,
            conditioning_fps=render_fps / stride,
            device=device,
        )


def trained_shift(model_config: Any) -> float:
    """The noise shift a checkpoint trained with at its own resolution."""
    shift = model_config.rectified_flow_training_config.shift
    return float(
        shift[model_config.resolution] if isinstance(shift, Mapping) else shift
    )


class PointCloudSampleOverrides(OmniSampleOverrides):
    # These default to None, so a command-line default never replaces a request's own value.
    point_cloud_render_path: ResolvedFilePath | None = None
    """The point-cloud render, a video whose frame rate rounds to the request's ``fps``, or a
    strided render labelled with a whole multiple of it."""
    view_paths: list[ResolvedFilePath] | None = None
    target_height: int | None = None
    """Height of the generated clip; its width follows the render's aspect ratio. Defaults to the
    height the checkpoint was trained at. Cosmos's own ``resolution`` does not set the canvas but
    must be a video tier Cosmos accepts (720 for a 960-high checkpoint)."""
    erp_caption_suffix: Suppress[bool | None] = None
    """Set from the checkpoint by ``run``: whether to append ``ERP_VIDEO_PROMPT`` to prompts."""
    circular_erp: Suppress[bool | None] = None
    """Set from the checkpoint by ``run``: whether to resize renders across the ERP seam."""
    refuse_upscaling: Suppress[bool | None] = None
    """Set from the checkpoint by ``run``: whether to refuse renders smaller than the canvas."""

    def _requested(self, field: str) -> Any:
        """A field's value from the request or its defaults file, before Cosmos's own defaults."""
        value = getattr(self, field)
        if value is None and self.defaults_file is not None:
            value = json.loads(self.defaults_file.read_text()).get(field)
        return value

    @override
    def build_sample(self, *, model_config: Any) -> PointCloudSampleArgs:
        # Cosmos would silently round any other length up to 4n+1.
        num_frames = self._requested("num_frames")
        if num_frames is not None and (num_frames < 5 or (num_frames - 1) % 4 != 0):
            raise ValueError(f"num_frames must be 4n+1 with n >= 1, got {num_frames}")
        # Without a requested shift, sample with the training shift, not Cosmos's mode default.
        if self._requested("shift") is None:
            self.shift = trained_shift(model_config)
        # Cosmos merges the request's defaults file into these fields while building.
        sample = super().build_sample(model_config=model_config)
        if self.point_cloud_render_path is None or not self.view_paths:
            raise ValueError(
                "point-cloud requests need point_cloud_render_path and view_paths"
            )
        if self.vision_path is not None:
            raise ValueError(
                "point-cloud requests use a render and input images, not vision_path"
            )
        # Point-cloud training writes its clip height into the model config's resolution.
        target_height = (
            int(model_config.resolution)
            if self.target_height is None
            else self.target_height
        )
        if target_height <= 0 or target_height % TOKEN_PIXELS != 0:
            raise ValueError(
                f"target_height must be a positive multiple of {TOKEN_PIXELS}, got {target_height}"
            )
        if sample.num_outputs != 1:
            raise ValueError("point-cloud inference requires num_outputs=1")
        # The target is generated whole; no frame of it is given.
        if sample.condition_frame_indexes_vision:
            raise ValueError(
                "point-cloud requests take no condition_frame_indexes_vision"
            )
        return PointCloudSampleArgs.model_validate(
            sample.model_dump()
            | {
                "point_cloud_render_path": self.point_cloud_render_path,
                "view_paths": self.view_paths,
                "target_height": target_height,
                "erp_caption_suffix": bool(self.erp_caption_suffix),
                "circular_erp": bool(self.circular_erp),
                "refuse_upscaling": bool(self.refuse_upscaling),
            }
        )


class PointCloudSetupArgs(OmniSetupArgs):
    # pyrefly: ignore[bad-override]
    sample_overrides: PointCloudSampleOverrides

    @override
    @classmethod
    def get_sample_overrides_cls(cls) -> type[SampleOverrides]:
        return PointCloudSampleOverrides

    @override
    @classmethod
    def get_sample_args_cls(cls) -> type[SampleArgs]:
        return PointCloudSampleArgs


class PointCloudSetupOverrides(OmniSetupOverrides):
    # pyrefly: ignore[bad-override]
    sample_overrides: PointCloudSampleOverrides = PointCloudSampleOverrides()

    # Mirrors OmniSetupOverrides.build_setup(), which hard-codes OmniSetupArgs and offers no hook
    # for a subclass's setup args.
    @override
    def build_setup(
        self,
        world_size: int | None = None,
        local_world_size: int | None = None,
        device_memory_bytes: int | None = None,
    ) -> PointCloudSetupArgs:
        self._build_setup()
        self._build_checkpoint(checkpoints=self.CHECKPOINTS)
        self._build_parallelism(
            world_size=world_size,
            local_world_size=local_world_size,
            device_memory_bytes=device_memory_bytes,
        )
        return self._build(PointCloudSetupArgs)


class InferenceArgs(OmniInferenceArgs):
    # pyrefly: ignore [bad-override, missing-argument]
    setup: PointCloudSetupOverrides = PointCloudSetupOverrides.model_construct()


def run(arguments: Sequence[str]) -> None:
    args = parse_arguments(arguments, InferenceArgs, description=__doc__)
    contract = inspect_point_cloud_checkpoint_config(Path(args.setup.config_file))
    # Command-line sample overrides win over every request's own fields.
    overrides = args.setup.sample_overrides
    overrides.erp_caption_suffix = contract.erp_caption_suffix
    overrides.circular_erp = contract.circular_erp
    overrides.refuse_upscaling = contract.refuse_upscaling
    run_inference(args)

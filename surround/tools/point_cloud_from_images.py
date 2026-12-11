# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Reconstruct a metric point cloud from a few input images with MapAnything.

MapAnything (https://github.com/facebookresearch/map-anything) predicts a metric point map and a
camera for every input image. This keeps every valid pixel of every input image as a coloured
point and writes the points, colours and cameras in the frame of the first input image's camera:
OpenCV axes (x right, y down, z forward), in metres. Camera paths for ``render_point_cloud`` use
the same frame, so a path written against one reconstruction of the input images fits another.

    python -m surround.tools.point_cloud_from_images --images images/ --output cloud.npz

MapAnything comes with Surround's ``tools`` extra; this needs a GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


def image_paths(folder: Path) -> list[Path]:
    paths = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"no input images in {folder}")
    return paths


def reconstruct(
    images: list[Path], *, model_name: str, device: str
) -> dict[str, np.ndarray]:
    """Points [N,3] float32, colours [N,3] uint8, cameras [V,4,4] and intrinsics [V,3,3]."""
    from mapanything.models import MapAnything
    from mapanything.utils.image import load_images

    model = MapAnything.from_pretrained(model_name).to(device)
    views = load_images([str(p) for p in images])
    predictions = model.infer(
        views,
        memory_efficient_inference=True,
        use_amp=True,
        amp_dtype="bf16",
        apply_mask=True,
        mask_edges=True,
    )
    cameras = np.stack(
        [p["camera_poses"][0].float().cpu().numpy() for p in predictions]
    ).astype(np.float64)  # [V,4,4] cam2world
    # Express everything in the first input image's camera frame.
    first_from_world = np.linalg.inv(cameras[0])
    points, colors = [], []
    for prediction in predictions:
        mask = prediction["mask"][0, ..., 0].bool().cpu().numpy()  # [H,W]
        world = prediction["pts3d"][0].float().cpu().numpy()[mask]  # [n,3]
        points.append(world @ first_from_world[:3, :3].T + first_from_world[:3, 3])
        image = prediction["img_no_norm"][0].float().cpu().numpy()[mask]  # [n,3] in [0,1]
        colors.append(np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8))
    return {
        "points": np.concatenate(points).astype(np.float32),
        "colors": np.concatenate(colors),
        "camera_to_world": (first_from_world @ cameras).astype(np.float32),
        "intrinsics": np.stack(
            [p["intrinsics"][0].float().cpu().numpy() for p in predictions]
        ).astype(np.float32),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--images", type=Path, required=True, help="folder of input images")
    parser.add_argument("--output", type=Path, required=True, help="output .npz")
    parser.add_argument(
        "--model",
        default="facebook/map-anything",
        help="MapAnything checkpoint on Hugging Face (facebook/map-anything-apache for Apache 2.0)",
    )
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    images = image_paths(args.images)
    cloud = reconstruct(images, model_name=args.model, device=device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, images=np.array([p.name for p in images]), **cloud)
    print(f"wrote {len(cloud['points'])} points from {len(images)} input images to {args.output}")


if __name__ == "__main__":
    main()

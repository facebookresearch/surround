# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""Write a Surround inference request for a point-cloud render, its input images and a prompt.

    python -m surround.tools.make_request --render render.mp4 --images images/ \
        --prompt prompt.txt --model bidir --output request.jsonl

The request asks for as many frames as the render has, at the render's frame rate, generated at
the checkpoint's own height. ``--model`` picks the sampling the checkpoints were made for: the
bidirectional models take 40 steps with guidance 3, the autoregressive ones their 4 distilled
steps without guidance. Autoregressive models generate in blocks of 7 latent frames, so their
renders need 28k - 3 frames (81 works for both kinds).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from importlib import resources
from pathlib import Path

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")
SAMPLING = {
    "bidir": {"guidance": 3.0, "num_steps": 40},
    "ar": {"guidance": 1.0, "num_steps": 4},
}
# Caption and noise settings the released models were evaluated with.
REQUEST_DEFAULTS = {
    "resolution": "720",
    "seed": 1,
    "duration_template": "The video is {duration:.1f} seconds long and is of {fps:.0f} FPS.",
    "resolution_template": "This video is of {height}x{width} resolution.",
    "negative_metadata_mode": "same",
    "inverse_duration_template": "The video is not {duration:.1f} seconds long and is not of {fps:.0f} FPS.",
    "inverse_resolution_template": "This video is not of {height}x{width} resolution.",
    "negative_prompt_keep_metadata": True,
    "sigma_max": 80.0,
    "normalize_cfg": False,
    "shift": 5.0,
    "guidance_interval": None,
}


def default_negative_prompt() -> str:
    """Cosmos's default negative prompt, serialized as the evaluation requests carried it."""
    path = resources.files("cosmos_framework.inference") / "defaults" / "neg_prompts.json"
    return json.dumps(json.loads(path.read_text()))


def probe_video(path: Path) -> tuple[int, float]:
    """Frame count and frame rate of a video, by ffprobe."""
    output = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
            "-show_entries", "stream=nb_read_frames,r_frame_rate", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    stream = json.loads(output)["streams"][0]
    numerator, denominator = stream["r_frame_rate"].split("/")
    return int(stream["nb_read_frames"]), float(numerator) / float(denominator)


def build_request(
    render: Path, images: Path, prompt: str, model: str, *, name: str, seed: int
) -> dict[str, object]:
    """The request for a render, a folder of input images and a prompt, with ``model``'s sampling."""
    frames, fps = probe_video(render)
    if (frames - 1) % 4 != 0:
        raise ValueError(f"{render} has {frames} frames; Surround needs 4n + 1")
    if model == "ar" and (frames + 3) % 28 != 0:
        raise ValueError(f"{render} has {frames} frames; autoregressive models need 28k - 3")
    if abs(fps - round(fps)) > 1e-6:
        raise ValueError(f"{render} runs at {fps:g} fps; use a whole frame rate")
    views = sorted(
        str(p.resolve()) for p in images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not views:
        raise ValueError(f"no input images in {images}")
    return {
        "name": name,
        "prompt": prompt.strip(),
        "point_cloud_render_path": str(render.resolve()),
        "view_paths": views,
        "num_frames": frames,
        "fps": round(fps),
        **REQUEST_DEFAULTS,
        **SAMPLING[model],
        "seed": seed,
        "negative_prompt": default_negative_prompt(),
    }


def write_request(request: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(request) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--render", type=Path, required=True, help="point-cloud render .mp4")
    parser.add_argument("--images", type=Path, required=True, help="folder of the input images")
    parser.add_argument("--prompt", type=Path, required=True, help="text file with the prompt")
    parser.add_argument("--model", choices=sorted(SAMPLING), required=True)
    parser.add_argument("--output", type=Path, required=True, help="output .jsonl")
    parser.add_argument("--name", default=None, help="sample name (defaults to the render's)")
    parser.add_argument("--seed", type=int, default=REQUEST_DEFAULTS["seed"])
    args = parser.parse_args()
    request = build_request(
        args.render,
        args.images,
        args.prompt.read_text(),
        args.model,
        name=args.name or args.render.stem,
        seed=args.seed,
    )
    write_request(request, args.output)
    print(
        f"wrote {args.output}: {request['num_frames']} frames at {request['fps']} fps, "
        f"{len(request['view_paths'])} input images, {args.model}"
    )

if __name__ == "__main__":
    main()

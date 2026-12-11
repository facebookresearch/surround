# Your Own Scenes

A scene needs a few input images, a camera path and a prompt. Reconstruct the input images into a point cloud, then
generate:

```bash
python -m surround.tools.point_cloud_from_images --images my_scene/images --output work/my_scene/cloud.npz
python -m surround.generate --images my_scene/images --points work/my_scene/cloud.npz \
    --path my_scene/path.json --prompt my_scene/prompt.txt \
    --checkpoint checkpoints/surround-bidir-1440 --output outputs/my_scene
```

## Input Images

Use a few overlapping images of one scene, taken from different places; the example scene in `demo/nyc_living` has
seven, at 960×544. Surround shows them to the model at their own size, so resize large photos first.

MapAnything reconstructs the input images into a metric point cloud in the frame of the first input image's camera;
`--model facebook/map-anything-apache` selects its Apache 2.0 checkpoint. Any other reconstruction works as well if
it is metric and in that frame: `cloud.npz` holds `points` [N, 3] and `colors` [N, 3] (uint8, or floats in
[0, 1]).

## Camera Paths

`path.json` holds the frame rate and one camera-to-world matrix per frame, in the frame of the first input image's
camera: OpenCV axes (+X right, +Y down, +Z forward), in metres. The identity matrix is the first input image's camera,
and the middle column of the equirectangular video looks along each camera's +Z. This path moves 1 m forward from the
first input image's camera in 81 frames at 15 fps:

```python
import json

import numpy as np

poses = []
for t in np.linspace(0.0, 1.0, 81):
    camera_to_world = np.eye(4)
    camera_to_world[2, 3] = 1.0 * t  # metres along the first camera's viewing direction
    poses.append(camera_to_world.tolist())
with open("path.json", "w") as f:
    json.dump({"fps": 15, "camera_to_world": poses}, f)
```

Paths have 4n + 1 frames, and the autoregressive checkpoints, which generate 7 latent frames per block, need 28k − 3
(25, 53, 81, 109, …). Paths work best when they:

- start at or near an input image's camera,
- stay where the input images saw the scene, so the render has few large black regions,
- keep some distance from walls and furniture, where the points turn into coarse blocks.

`surround.generate` writes `render.mp4`, the point cloud rendered along the path: what the model sees. To check a path
before generating, render it on its own with
`python -m surround.tools.render_point_cloud --points cloud.npz --path path.json --output render.mp4`.

## Prompts

Describe what the scene looks like: the kind of place, its materials, colours and lighting, and the main objects in
it, as in `demo/nyc_living/prompt.txt`. The `--prompt` of `surround.generate` takes the text itself or a file
holding it.

## Seeds

Samples vary with `--seed`, and with the GPU model, whose random numbers differ for the same seed. To try another seed,
reuse the render:

```bash
python -m surround.generate --images my_scene/images --render outputs/my_scene/render.mp4 \
    --prompt my_scene/prompt.txt --checkpoint checkpoints/surround-bidir-1440 --output outputs/my_scene --seed 2
```

Each seed gets its own folder, `outputs/my_scene/seed2/vision.mp4` here. `surround-bidir-1440` needs about 96 GB of
GPU memory for an 81-frame clip.

## Renders of Your Own

`surround.generate` runs three steps that are also available separately, for example to condition on a render made
another way:

```bash
python -m surround.tools.render_point_cloud --points cloud.npz --path path.json --output render.mp4
python -m surround.tools.make_request --render render.mp4 --images my_scene/images \
    --prompt my_scene/prompt.txt --model bidir --output request.jsonl
python -m surround.inference.cli -i request.jsonl -o outputs \
    --checkpoint-path checkpoints/surround-bidir-1440 --config-file checkpoints/surround-bidir-1440/config.json \
    --parallelism-preset latency --max-num-seqs 1 --no-guardrails --no-use-torch-compile --no-use-ema-weights
```

Pass `--model ar` to `make_request` for the autoregressive checkpoints. The video is written to
`outputs/render/vision.mp4`, named after the render (`make_request --name` changes it). Renders are 3840×1920
equirectangular videos, black where no point lands; the models were trained on point renders like these, so renders
that look very different give less reliable results.

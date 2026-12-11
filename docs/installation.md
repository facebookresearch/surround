# Installation Details

## Standard Install

Surround needs Linux with an NVIDIA GPU, Python 3.13 and PyTorch 2.10:

```bash
micromamba create -n surround -c conda-forge python=3.13 ffmpeg -y
micromamba activate surround
python -m pip install -r requirements/cu130.txt
python -m pip install -e third_party/cosmos-framework -e ".[tools]"
```

`requirements/cu130.txt` installs PyTorch 2.10 for CUDA 13.0 with the attention kernels built for it; use
`requirements/cu128.txt` for CUDA 12.8. The second command installs the
[Cosmos framework](https://github.com/NVIDIA/cosmos-framework) Surround runs on, from `third_party/cosmos-framework`,
and Surround itself. Drop `[tools]` if you condition on renders of your own rather than reconstructing input images. The
Python packages are pinned to the versions the released checkpoints were validated with.

## CUDA Versions and Attention Kernels

| Requirements file | CUDA | PyTorch |
|---|---|---|
| `requirements/cu130.txt` | 13.0 | 2.10.0 |
| `requirements/cu128.txt` | 12.8 | 2.10.0 |

Both files install prebuilt attention kernels from NVIDIA's
[cosmos-dependencies](https://github.com/nvidia-cosmos/cosmos-dependencies) index, and Surround needs them:
FlashAttention 2 (Ampere and newer) and FlashAttention 3 (Hopper) on x86_64, and NATTEN, which Blackwell GPUs use and
which is the fallback on the others. Surround picks the fastest one your GPU supports; the cuDNN attention backend
stays off, since it needs a newer cuDNN than PyTorch 2.10 ships. The prebuilt kernels exist only for Python 3.13,
which is why the environment uses Python 3.13.

## Hugging Face Access

The checkpoints are in a gated repository: accept the license on
[`facebook/surround`](https://huggingface.co/facebook/surround) and log in with `hf auth login` before downloading.
The first run also downloads the remaining model components, pinned to the versions the checkpoints were validated
with, into the Hugging Face cache. Set `HF_HOME` to keep the cache elsewhere than `~/.cache/huggingface`, and
`HF_HUB_OFFLINE=1` to run from it on a machine without network access.

## Input Images to Point Clouds

The `tools` extra installs [MapAnything](https://github.com/facebookresearch/map-anything) at a pinned commit, for
`surround.tools.point_cloud_from_images`, and pyrender for the point-cloud renderer, which draws offscreen through
EGL and so runs without a display. It pins pyrender 0.1.45 with its PyOpenGL 3.1.0 and OpenCV 4.10, the versions
that reproduce the renders the models were trained on exactly; newer OpenCV releases resample the equirectangular
frame slightly differently, and newer PyOpenGL releases can crash with this pyrender. The requirements files pin
torchaudio, which MapAnything needs, to the build matching their PyTorch.

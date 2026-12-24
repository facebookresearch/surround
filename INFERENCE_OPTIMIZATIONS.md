# Optional autoregressive inference optimizations

The default generation path is unchanged. Two independent options apply to the
released vision-only autoregressive checkpoints:

- `--lean-preparation`: skip encoding the unconditioned target and the generic
  diffusion sampler's unused noise/mask initialization. Input photographs and
  rendered conditioning are still encoded, and the AR sampler is unchanged.
- `--width-only`: retain the full latent panorama, global VAE attention and
  temporal caches. Keep full width through the first two upsampling groups,
  then restrict the remaining decoder stages using their spatial dependencies.
  Preserving the early full-width computations reduces numerical differences
  caused by shape-dependent convolution arithmetic. The output is a centered,
  approximately 90° × 90° equirectangular crop, not a full panorama or a
  rectilinear perspective image. Its bounds are recorded in `viewport.json`.
  Viewport decoding is near-lossless rather than bitwise identical.

## Reproducing the NYC Living benchmark

Use the official seven photos, prompt and 81-frame path. Generate the conditioning
render once using the standard reconstruction/rendering tools, then reuse the
same render for each configuration. Use a fresh output directory for each trial.

```bash
mkdir -p outputs/official81
python -m surround.tools.point_cloud_from_images \
    --images demo/nyc_living/images --output outputs/official81/cloud.npz
python -m surround.tools.render_point_cloud \
    --points outputs/official81/cloud.npz --path demo/nyc_living/path.json \
    --output outputs/official81/render.mp4
```

```bash
python -m unittest discover -s tests -p test_inference_optimizations.py

set -o pipefail
root=outputs/nyc_benchmark
mkdir -p "$root"
for mode in combined baseline preparation; do
    flags=()
    [ "$mode" = preparation ] && flags=(--lean-preparation)
    [ "$mode" = combined ] && flags=(--lean-preparation --width-only)
    python -u -m surround.generate \
        --images demo/nyc_living/images \
        --render outputs/official81/render.mp4 \
        --prompt demo/nyc_living/prompt.txt \
        --checkpoint checkpoints/surround-ar-960 \
        --output "$root/$mode" --seed 1 --profile "${flags[@]}" \
        2>&1 | tee "$root/$mode.log" || break
done
```

`--profile` is optional benchmark instrumentation: synchronized stage latency,
allocated/reserved GPU memory, generated latent SHA256 and invocation time.
Compare the original video against the exact viewport bounds. The input
preparation change should preserve the latent hash and decoded RGB exactly.
The combined path should preserve the latent hash and produce a near-identical
crop. Peak allocated memory across all stages can remain unchanged because
render encoding still dominates.

## Measured results

All runs use `surround-ar-960`, seed 1 and 81 frames. NYC Living uses all seven
original input photographs. Replica results average all 18 scenes using
reconstructed paths and four input views per scene, not the paper's exact
evaluation split. The optimized runs reuse previously recorded original
baselines on the corresponding GPU model; timing variation between runs
is possible. Core inference comprises preparation, rollout and VAE decoding.

| Metric | NYC H200 NVL | NYC RTX PRO 6000 Blackwell | Replica H200 NVL |
| --- | ---: | ---: | ---: |
| Input preparation (s) | 6.075 → 3.279 | 10.209 → 5.543 | 6.260 → 3.231 |
| VAE decoding (s) | 10.157 → 3.932 | 17.465 → 6.790 | 10.180 → 3.961 |
| Core inference (s) | 28.069 → 18.988 | 65.747 → 50.198 | 27.800 → 18.551 |
| Full invocation (s) | 51.322 → 37.212 | 108.433 → 78.782 | 51.011 → 36.320 |
| Decoder incremental peak (GiB) | 24.17 → 9.06 | 24.16 → 9.06 | 24.17 → 9.06 |
| Peak allocated (GiB) | 57.44 → 57.44 | 57.43 → 57.43 | 57.41 → 57.41 |

| Output fidelity | NYC H200 NVL | NYC RTX PRO 6000 Blackwell | Replica H200 NVL |
| --- | ---: | ---: | ---: |
| Identical latent hashes | 1/1 | 1/1 | 18/18 |
| Exact RGB channel agreement | 99.57% | 99.71% | 99.73% |
| MAE (0–255) | 0.00622 | 0.00431 | 0.00391 |
| Pooled PSNR (dB) | 68.01 | 69.54 | 70.10 |

Preparation-only produced identical latent hashes and pixel-identical videos
in the earlier paired runs. Fidelity is measured against the matching region
of the corresponding original-model video, not ground-truth scene accuracy.
Numerical equivalence on other GPU architectures is not guaranteed.

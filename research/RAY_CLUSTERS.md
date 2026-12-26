# Can one decision replace a group of screen rays?

The range already traces one phase of each 2 × 2 screen block. We grouped those sparse samples again. A 4 × 4 tile has four ray positions. An 8 × 8 tile has sixteen. In each tile we reveal a checkerboard half, then predict **how much error we would incur if we skipped the other half**. A low score lets the tile reuse the mean of the revealed values. A high score spends the remaining rays. This costs one decision per tile and ray type.

## Does the pattern contain information?

We [captured](../demo/tools/quality/ray-clusters.mjs) the WebGPU ray map and corresponding positions, normals, motion, material and lighting before reconstruction. Six training paths and eight separate development paths each contribute four frames at 640 × 360. All paths share the same room. The reserved acceptance clips remain unused.

The [predictor](../demo/tools/quality/ray_clusters.py) is a 14 → 16 → 1 SiLU network with 257 parameters. Inputs include the pilot mean, standard deviation and range, plus geometry, material, motion and lighting variation. Each tile size and ray type gets its own fit with 600 Adam steps and one training seed. The target is log(1 + 10,000 × squared error averaged over the hidden values). The predictor never sees the hidden ray results as inputs.

We separately rank fully occupied shadow and reflection tiles. Mixed occupancy keeps the original samples. Each method skips the same number of tiles in each frame. The surface rule prioritizes samples on the same object with compatible normals and depth, then ranks by pilot variation. The oracle sees the missing rays and is for context only.

| Tile and signal | Active samples omitted | Random RMS | Pilot variation | Surface rule | Learned | Oracle |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 × 4 shadow | 22.94% | 0.2124 | 0.1853 | 0.1840 | **0.1653** | 0.0190 |
| 4 × 4 reflection | 22.26% | 0.0689 | 0.0461 | 0.0459 | **0.0383** | 0.0025 |
| 8 × 8 shadow | 20.23% | 0.1893 | **0.0894** | 0.0900 | 0.0933 | 0.0548 |
| 8 × 8 reflection | 18.98% | 0.0689 | **0.0225** | 0.0227 | 0.0226 | 0.0039 |

These rows skip the second half of 50% of eligible tiles. Compare methods within a row. Shadow targets are the blocked share of the ceiling strip. Reflection targets are log(1 + linear RGB). Errors are over omitted values, including sample noise. These values measure neither final image error nor FPS. The sample counts differ across tile sizes. Counts are based on eligible screen positions and do not measure triangle intersections.

The smaller tile gives a learned advantage over the two rules tested. The larger tile gives a better simple estimate with more observations. Results change with the budget. At 25% selection the 8 × 8 shadow predictor reduced RMS from 0.0923 to 0.0626. At 50%, 24.1% of its selected shadow tiles still missed at least one value by more than 0.1. That is a warning about small shadows.

[All three budgets and failure counts](ray-clusters.json)

## GPU cost screen

The [half-sample shader](../demo/tools/quality/half-trace.mjs) packs one checkerboard parity into the left side of the ray target. It flips parity after four phases so every screen pixel gets a turn in eight frames. It uses the existing reconstruction with a missing-sample flag. This is an aggressive cost test. It skips half the positions unconditionally, runs no tile classifier and has no second pass for difficult tiles. The predictor above was evaluated offline.

Two [paired native 1080p tours](range-half-trace.json) with the same neural renderer and no readback gave these measurements.

| Run | Trace mean ms | Frame mean ms | Frame median ms | Frame p95 ms | Uncapped render FPS |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original → half | 1.100 → 0.925 | 9.810 → 9.725 | 8.978 → 8.782 | 16.843 → 16.450 | 77.23 → 74.87 |
| Reversed order | 1.048 → 0.908 | 9.108 → 8.981 | 8.520 → 8.258 | 13.566 → 13.959 | 84.07 → 83.68 |

The trace pass won 54 and 55 of 59 blocks. Whole-frame GPU savings were 0.08 and 0.13 ms. Elapsed FPS includes waits outside the GPU timestamps. Those rose by 29.6 and 11.0 ms per 60-frame block. We found no end-to-end speedup. This test did not check equal image quality. Reducing the sample count can increase noise.

**Decision.** Keep full sampling in the game. A second pass that reads tile statistics, runs a network and traces difficult tiles has little room to pay for itself with this implementation. A future test could fuse reuse into the existing reconstruction pass or exploit the same patterns when several rays per sample are necessary.

## Reproduce

From `demo/` with the [native dependencies](../demo/tools/quality/README.md), NumPy and PyTorch, use fresh tags and run one command at a time.

```sh
node tools/quality/ray-clusters.mjs tiles 640
python tools/quality/ray_clusters.py .research/range-quality/tiles
python tools/quality/test_ray_clusters.py
node --expose-gc tools/quality/paired.mjs half-a 1920 60 range-half
```

Set `PAIR_REVERSE=1` and `PAIR_CREATE_TRIAL_FIRST=1` for the second timing run with a fresh tag. Use `node tools/quality/paired-summary.mjs half-a half-b` to check the paired frames and summarize GPU time.

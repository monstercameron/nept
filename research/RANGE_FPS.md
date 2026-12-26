# Can prediction buy more frames in Range 20?

**Best matched run at native 1080p — 99.64 FPS with all networks, 102.20 FPS with the hand-written temporal filter and no inference.** Removing inference saved 0.27 ms of GPU time in this pair. The reversed comparison saved 0.16 ms. There is no evidence here for a neural speedup at the same ray budget.

## Two complete alternatives

Both alternatives use fixed rules for patch lighting, reflections and shadows. One uses constants in the existing display filter. The other uses a hand-written temporal filter. Both skip the two NeDO steps per physics tick and keep wind, impact response and five red-black relaxation sweeps. The standard setup still checks the checkpoints before timing. No inference is dispatched during the non-neural replay.

All versions use the current directional traversal, early strip termination, [moving shadow repair](SHADOW_HISTORY.md), two coverage planes, 180-degree shutter, Jolt trajectory, lights and effects. Seed 23, 29 shots, 12 cuts. The native WebGPU test alternates 60-frame blocks and drops the first block from each renderer. Each row has 3,540 measured frames per side. Reverse changes both creation order and which renderer goes first. GPU times span the first through last timestamp. FPS includes submission and waiting, excluding shared simulation, loading, readback and presentation. The original browser route starts at 30 Hz. The release links for [learned](https://monstercameron.github.io/nept/demo/?range&fps=max) and [analytic](https://monstercameron.github.io/nept/demo/?range&fps=max&preset=analytic) open at display speed. Press U to change pacing.

| Control and order | Neural FPS | Control FPS | Mean GPU ms, neural / control | Median | p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed | 95.42 | 102.03 | 8.06 / 7.57 | 7.80 / 7.41 | 10.55 / 9.50 |
| Fixed, reverse | 79.88 | 78.94 | 9.34 / 9.23 | 8.45 / 7.93 | 13.89 / 14.16 |
| Analytic, reverse | 99.64 | 102.20 | 7.75 / 7.49 | 7.54 / 7.14 | 10.16 / 10.42 |
| Analytic | 86.24 | 87.23 | 8.75 / 8.60 | 8.06 / 7.73 | 13.43 / 13.76 |

Only compare within rows. Background load varied. In a separate identical-code pair, FPS differed by 1.7%. The fastest control also had a slightly worse p95 GPU time in both orders. The largest consistent saving came from cloth (0.27–0.32 ms). Replacing the lighting predictor alone is unlikely to help. The whole estimate pass changed by under 0.004 ms between arms.

## How similar are the images?

In a [separate replay](range-1080-difference.json) against the analytic version, 503 final images covered all switches and 145 flash frames. Mean absolute RGB difference was 0.59 levels out of 255. RMS difference was 3.46. In 1.27% of pixels at least one channel differed by more than eight levels. The worst frame by RMS was 2128 at 12.50 levels. Neither arm is a reference. The averages can hide local differences and the fabric follows different trajectories.

An [earlier dense comparison](../demo/results/quality/tour/ablation.json) on four development paths at 768 × 432 found mean RGB RMS errors of 3.57 for learned, 3.59 for analytic and 4.15 for fixed. The learned display improved on constants, while the hand-written temporal filter closed most of the gap. That comparison predates these renderer changes.

[All paired timings](range-1080-pairs.json) · [Commands](../demo/tools/quality/README.md#current-range-with-and-without-inference) · [Filter replacements](../demo/tools/quality/fixed-rules.mjs)

Set `PAIR_VERIFY=1` for a separate image comparison with the `range-analytic` arm. Summarize it with the same command. Never use a readback run to infer FPS.

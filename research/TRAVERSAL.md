# Can the same rays finish sooner?

26 December 2026 · [Research index](README.md) · [Native replay instructions](../demo/tools/quality/README.md)

**Enabled in the range.** The final 1080p comparison saved 0.37 ms of mean GPU time with exact agreement on all 503 sampled frames. The elapsed difference was about one frame per second, within the variation observed with identical code. Try the [updated tour](https://monstercameron.github.io/nept/demo/?range&fps=max&seed=23) or the [original traversal](https://monstercameron.github.io/nept/demo/?range&fps=max&seed=23&traversal=original) separately.

The range schedules 21,004 lighting jobs in a normal frame, drawn from 167,793 active vertices. Adjacent GPU lanes can end up searching unrelated parts of the scene. We tested grouping the rays so that more lanes can read the same parts of the acceleration structure. We also tested stopping a ceiling shadow ray at its first blocker. A reflection needs the nearest surface. The ceiling shadow test only asks whether the ray is blocked.

## What changed

- **Spatial order** sorts positions by a Morton code, which interleaves bits of their three coordinates.
- **Directional order** groups nearby positions by the dominant face of the normal and the initial ray's azimuth sector. This is a prediction made once at load time. The weapon moves, the cloth deforms and the ray sequence advances.
- **First blocker** changes only the ceiling visibility query. Bounce and reflection rays still find the closest hit.

The [permutation](../demo/src/range/gather-order.js) stays inside each scheduled phase. The original vertex ID determines the sample sequence. A [mesh test](../demo/test/range-schedule.test.js) checks that every phase still contains the same IDs and that all other vertex bytes survive. The same neural models run on both sides.

## Short screening runs

Native WebGPU, RTX Spark N1X, 640 × 360, eight seconds per arm, seven measured blocks of 60 frames. Values below are mean GPU milliseconds. Compare within a row because machine load changed between runs.

| Change | Original | Trial | Difference in the gather pass |
| --- | ---: | ---: | ---: |
| Same code twice | 6.50 | 6.75 | +0.24 |
| Same code twice, reversed | 6.39 | 6.66 | +0.23 |
| First blocker | 6.43 | 6.86 | +0.21 |
| Spatial | 6.52 | 6.14 | −0.30 |
| Directional | 6.51 | 6.11 | −0.36 |
| Spatial and first blocker | 7.24 | 6.88 | −0.32 |
| Directional and first blocker | 6.29 | 5.89 | −0.41 |

Both orderings were worth investigating. The short tests barely separated them. The combined directional version advanced to the full tour. We cannot attribute an additional gain to first-blocker termination from this table.

The unchanged pair gave 142 and 94 rendered frames per second in one run, despite a difference of only 0.25 ms in mean GPU time. Reversing creation and submission order gave 117 and 105. Occasional long waits occurred outside the GPU spans. All waits remain in the reported rendering rates.

## Full tour protocol

Use one seeded Jolt trajectory and two independent sets of render targets, cloth, lighting and temporal histories. Both arms share the device and immutable textures. Alternate the order every 60 frames. Replay 3,600 frames per arm with the unlocked shutter, discard the first block of each for timing and retain the remaining 3,540. Repeat with reversed creation and submission order. Run an unchanged pair at the same resolution. The native rate includes submission and queue waits. Physics preparation, the browser and presentation are outside the timer.

A separate 640 × 360 replay compared 503 final RGBA frames byte for byte through the 29-shot tour. Every sampled frame matched. Sampling includes six fixed frames per second, every light switch and each frame with a visible muzzle flash. The verification run has readback stalls and contributes no timing data.

## 1920 × 1080 timing

Each cell shows original → trial. GPU times are milliseconds per frame. FPS uses elapsed time for the 59 measured blocks, including stalls between frames.

| Run | Render FPS | Mean GPU | Median GPU | GPU p95 | Mean gather | Mean trace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original created first | 50.45 → 54.60 | 14.96 → 14.13 | 14.16 → 13.43 | 23.92 → 22.81 | 2.72 → 2.33 | 1.60 → 1.39 |
| Trial created first, reversed blocks | 52.65 → 56.92 | 14.22 → 13.80 | 13.04 → 12.98 | 23.72 → 23.20 | 2.74 → 2.42 | 1.57 → 1.43 |
| Same original twice | 65.68 → 70.23 | 11.28 → 11.04 | 10.29 → 10.03 | 18.35 → 17.89 | 2.13 → 2.14 | 1.38 → 1.35 |

The one-time sort took 37.4 and 42.0 ms. Mean GPU time fell by 5.6% and 2.9%. The larger elapsed FPS changes of 8.2% and 8.1% include changes in time outside the GPU spans. Neither replay sustained 60 rendered FPS. Both p95 times exceed a 16.67 ms budget.

**How much can we attribute to traversal?** The unchanged pair differed by 6.9% in elapsed FPS. In that control the second arm spent about 45 ms less per 60-frame block outside the GPU spans. The corresponding differences in the two trials were 41 and 60 ms. We cannot promise an 8% FPS improvement. The control also ran under a different load, so subtracting its FPS difference from the trial results would be misleading.

The evidence is stronger inside the two affected GPU passes. Gathering was faster in 49 and 47 of 59 blocks, tracing in 53 and 49. With identical renderers the counts were 31 and 32. The combined mean saving in those two passes was 0.61 and 0.46 ms per frame, versus 0.02 ms in the control. Both passes saved time whether submitted first or second. These are repeated observations of one tour on one machine.

## Integrated renderer

The integrated version uses a WGSL pipeline constant for the shadow test and the same phase-preserving sort as the experiment. The [1920 × 1080 verification](traversal-1080-pixels.json) matched the original byte for byte on all 503 sampled frames, covering 12 circuit changes and 145 muzzle-flash frames. This tests the final image for one seed on this adapter. It cannot establish equivalence for unobserved frames or other drivers.

The [final paired replay](traversal-integrated.json) ran with the trial created first and submission order reversed. It measured **73.87 → 74.93 FPS**, mean GPU **10.33 → 9.97 ms**, median **9.76 → 9.37 ms** and p95 **14.68 → 14.68 ms**. The original was faster in this session than in the earlier trials too. Compare only within the pair. The sort cost 37.9 ms once at load time.

Gathering saved 0.32 ms and tracing saved 0.12 ms. Those passes ran faster in 56 and 49 of 59 blocks respectively. The whole frame was faster in 40 blocks. We enabled the combined path because both targeted passes improved consistently, whole-frame GPU time decreased across all three comparisons, p95 did not increase and sampled pixels matched. This is a traversal improvement. The tests kept all network weights fixed. The browser still starts at 30 Hz unless unlocked.

[Timing summaries and 360p coverage](traversal-pairs.json) · [Reproduction](../demo/tools/quality/README.md)

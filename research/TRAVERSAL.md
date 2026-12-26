# Can the same rays finish sooner?

26 December 2026 · [Research index](README.md) · [Native replay instructions](../demo/tools/quality/README.md)

The range schedules 21,004 lighting jobs in a normal frame, drawn from 167,793 active vertices. Adjacent GPU lanes can end up searching unrelated parts of the scene. We tested grouping the rays so that more lanes can read the same parts of the acceleration structure. We also tested stopping a ceiling shadow ray at its first blocker. A reflection needs the nearest surface. The ceiling shadow test only asks whether the ray is blocked.

## What changed

- **Spatial order** sorts positions by a Morton code, which interleaves bits of their three coordinates.
- **Directional order** groups nearby positions by the dominant face of the normal and the initial ray's azimuth sector. This is a prediction made once at load time. The weapon moves, the cloth deforms and the ray sequence advances.
- **First blocker** changes only the ceiling visibility query. Bounce and reflection rays still find the closest hit.

The [permutation](../demo/tools/quality/gather-order.mjs) stays inside each scheduled phase. The original vertex ID determines the sample sequence. A [mesh test](../demo/test/range-schedule.test.js) checks that every phase still contains the same IDs and that all other vertex bytes survive. The same neural models run on both sides.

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

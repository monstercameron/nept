# When the shadow moves and the camera stays still

The wood beneath a sliding can has zero screen velocity. The display filter can keep 97.8% of its old color, so the can arrives before its shadow. Watch the wood under the left red can in frame 24 at 720p.

| Original | Check moving blockers | Dense shadow reference |
| --- | --- | --- |
| ![Original](../demo/results/quality/shadow-trail/14-24-baseline.png) | ![Checked](../demo/results/quality/shadow-trail/14-24-crossing.png) | ![Reference](../demo/results/quality/shadow-trail/14-24-reference.png) |

The [CPU](../demo/src/range/shadow-crossing.js) finds rigid objects with bounds that moved more than 1 mm and expands the union of their two poses by the half-widths of the strip. The [shader](../demo/src/range/shadow-crossing.wgsl) checks effectively stationary receivers with valid history. If the center ray enters a changed region, compare eight strip positions against the old and new object poses. When the blocked count changes, retrace those eight positions through the entire scene and reject the old pixel color. The network weights stay the same.

## Measurements

The table reports RMS luminance error in 8-bit display levels on wood where the dense shadow changed. Each pair shows original → checked. The last column measures frame-to-frame variation on steady wood.

| 1080p slide | During motion | Eight frames after stopping | Steady wood |
| --- | ---: | ---: | ---: |
| Bottle 11, 32 cm | 18.56 → 1.69 | 13.92 → 1.77 | 0.062 → 0.085 |
| Bottle 8, 14 cm | 19.06 → 1.44 | 16.65 → 1.41 | 0.063 → 0.076 |
| Can 14, 12 cm | 31.47 → 2.61 | 24.61 → 1.98 | 0.061 → 0.065 |

All three passed the [thresholds](../demo/tools/quality/README.md#does-a-moving-prop-leave-a-shadow-trail) at [720p](../demo/results/quality/shadow-trail/720p.json) and [1080p](../demo/results/quality/shadow-trail/1080p.json). The earlier five-pixel color test failed on all three at 360p. Its added steady noise was 0.15–0.27 levels, above the 0.10 limit. A preliminary bottle slide passed the edge of the table and was discarded. The retained test verifies all four support corners every frame.

A [simpler control](../demo/results/quality/shadow-trail/swept-720p.json) refreshed all wood in the overlapping region using the same eight taps. At 720p it reduced moving error even further, to 1.30, 1.23 and 2.32. But steady wood variation rose to 0.58, 0.50 and 0.45 levels. It failed the flicker limit on every slide. Checking the actual blocker kept those values at 0.086, 0.082 and 0.067.

In the [1080p tour pairs](range-1080-pairs.json), checking blockers added 0.06 ms to reconstruction in both orders. Whole-frame GPU means were 8.26 → 8.24 and 7.87 → 8.03 ms. Uncapped native rendering ran at 91.9 → 90.8 and 95.4 → 94.2 FPS. Identical code gave 100.4 → 98.7 FPS. There is no demonstrated speed gain. The tour mostly moves the camera, so it rarely exercises the costly stationary branch.

The removal check measured 27.45 levels of contrast against a minimum of 15. On five fixed views at 960 × 540 over 180 frames after 128 warm-up frames, RMS temporal deviation agreed to four decimal places with the repair disabled and enabled.

## Limits and prior work

The dense baseline samples an 8 × 8 grid on the same ceiling strip with display accumulation off. It shares the rest of the renderer. Eight taps can miss thin occluders. Rotation that preserves bounds, deformation and submillimeter motion can escape detection. A blocker moving behind another blocker can cause an unnecessary refresh.

Old and new blocker tests have precedent in [Instant Caching for Interactive Global Illumination](https://doi.org/10.1111/j.1467-8659.2009.01435.x). Zeng et al. explain the mismatch between receiver and shadow motion in [Temporally Reliable Motion Vectors for Better Use of Temporal Information](https://doi.org/10.1007/978-1-4842-7185-8_25). This study makes no priority claim.

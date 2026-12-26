# Light transport experiments · 26 December 2026

[Taught bounce for moving props](MOVER_BOUNCE.md) asks whether a field trained offline can relight a moving crate or bottle sooner than the live cache. The comparison includes a regular probe grid.

[Moving surface samples](SLIDING.md) tests whether a connected grid can follow shadow edges better than adaptive insertion under the same lighting budget.

**What changed in the playable range?** The renderer now remembers which ceiling fixture lit each sampled surface. If another light switches, the surface keeps useful samples. When the primary light changes, four rays sample the new strip before the shader resumes its usual two rays per visit. Previously, a new measurement inherited the age of the geometric ray cache, which could leave a hanging target too dark for many frames.

## A light switch at 1080p

These are the same 216 × 180 pixels from the first frame after switching to circuit mask 2118. The reference averages 192 visits per surface. It shares the renderer’s lighting model.

| Original | Fixture history | Dense reference |
| --- | --- | --- |
| ![Original hanging target](../demo/results/quality/relighting/sparse-1.png) | ![Target relit with fixture history](../demo/results/quality/relighting/candidate-1.png) | ![Dense reference for the target](../demo/results/quality/relighting/reference-1.png) |

The original worst 32 × 32 square on the target fell from 37.73 to 8.45 levels of RGB error. The worst square anywhere in the new run was elsewhere and still measured 26.59. The table averages ten held-out light configurations at one fixed camera pose, with 480 measured frames per shader.

| Metric | Original | Fixture history |
| --- | ---: | ---: |
| RGB RMS error just after a switch, levels out of 255 | 1.572 | 1.197 |
| RGB RMS error after 24 frames | 1.474 | 1.126 |
| Pixels off by over 12 levels in any channel after 24 frames | 0.457% | 0.236% |
| Change in signed error between frames 23 and 24, RMS | 0.077 | 0.085 |
| Median GPU frame time | 7.86 ms | 7.80 ms |
| 95th percentile GPU frame time | 19.08 ms | 19.55 ms |

Spatial accuracy improved. Temporal variation rose slightly. These timings show no clear speed gain. At [68a6894](https://github.com/monstercameron/nept/commit/68a6894) the bottle-removal test still measured only 4.36 levels of shadow contrast against a 15-level minimum. The test uses another camera pose. No network was retrained for this change.

[Measurements](https://github.com/monstercameron/nept/blob/research/transport-controls/research/transport_controls/direct-history.json) · [Reproduction](https://github.com/monstercameron/nept/blob/research/transport-controls/demo/tools/quality/TRANSFER.md) · [Full-speed demo](https://monstercameron.github.io/nept/demo/?range&fps=max)

## Ceiling strip distribution

The old strip profile put very little light on surfaces directly beneath the diffuser. The revised profile adds a central lobe to all twelve ceiling fixtures. The change affects the whole room and leaves lamp, muzzle and flashlight behavior alone. The table above isolates the history change before this second adjustment.

Run `node tools/range-proof.mjs still walk bench cleared` from the demo folder. The bottle casts a shadow on a patch of wood. The test removes the bottle, then measures the same pixels after eight frames and again after 192 frames. A second patch on the same plank checks for changes outside the shadow.

| Bottle removal at 1280 × 720 | Previous profile | Revised profile | Acceptance |
| --- | ---: | ---: | ---: |
| Settled contrast in display levels | 4.36 | 27.61 | At least 15 |
| Error after eight frames as a share of contrast | 11.8% | 2.8% | At most 10% |
| Control drift as a share of contrast | 9.2% | 1.9% | At most 15% |

This tests response and visibility. The light distribution is an artistic choice, without measured fixture photometry.

| Previous distribution | Revised distribution |
| --- | --- |
| ![Entry view with the previous distribution](../demo/results/quality/relighting/still-before.jpg) | ![Entry view with revised lighting](../demo/results/quality/relighting/still-after.jpg) |
| ![Original bench](../demo/results/quality/relighting/bench-before.jpg) | ![Relit bench](../demo/results/quality/relighting/bench-after.jpg) |

### Moving tour

The [full 1080p tour](../demo/results/quality/relighting/fixture-1080.json) with the revised profile hit all 29 targets, including two cloth impacts. Native WebGPU rendered 3,601 frames in 82.33 seconds, or 43.7 frames per second of wall time. GPU median was 15.93 ms and p95 was 30.87 ms. 41.4% exceeded 16.67 ms. Browser presentation and the HUD are excluded.

The [earlier run](../demo/results/quality/tour/max-1080.json) finished in 43.52 seconds on the same machine. The timings varied even for passes whose shaders did not change. The runs took place at different times with other workloads active, so they do not isolate the cost of the lighting changes. Neither establishes sustained 60 FPS in a browser.

To reproduce from the demo directory, set `TOUR_MAX=1` and `TOUR_PROFILE=1`, then run `node tools/quality/tour.mjs fixture-1080 60 1920`. For the interactive version press U to toggle the frame cap.

### Paired moving comparison

The revised lighting did not raise throughput. Two short runs of each shader averaged **52.1 FPS with the original shader and 51.0 FPS with revised lighting**. The difference in elapsed time was about 2.3%, smaller than the difference between the two original runs. This small test cannot explain the much larger swing between the full tours.

| Run order | Elapsed seconds | Mean GPU frame | GPU p95 |
| --- | ---: | ---: | ---: |
| Original 1 | 9.04 | 14.60 ms | 22.15 ms |
| Revised 1 | 9.47 | 15.44 ms | 22.09 ms |
| Revised 2 | 9.41 | 15.39 ms | 23.79 ms |
| Original 2 | 9.41 | 15.63 ms | 22.61 ms |

[Paired measurements and shader hashes](../demo/results/quality/relighting/paired-motion.json). Each run rendered the first eight seconds of the same tour, including three hits and two light switches. The 481 timestamps, light masks, switch flags, flashlight states and muzzle flash values matched across runs. The GPU summaries exclude the first 30 frames. Wall throughput uses all frames. The later blackout and cloth encounters are outside this short comparison.

To reproduce, export the original shader with `git show 00a7632:demo/src/range/transport.wgsl` from the repository root. Use the revised file from ca709bd. Set `TOUR_TRANSPORT` to the absolute path of each shader in the order above with `TOUR_MAX=1` and `TOUR_PROFILE=1`. From the demo directory, run `node tools/quality/tour.mjs TAG 60 1920 0 8` with a new tag each time.

### Stationary flicker

After 128 warmup frames, we measured 180 more frames at 960 × 540 in each of five stationary views. The mean absolute change between successive frames ranged from 0.002 to 0.008 luminance levels out of 255. Across the five views, at most 0.023% of pixels spanned more than five levels. The largest single pixel range was 13.64 levels. The image still has local variation. This test excludes camera motion and switching lights.

[Stationary results](../demo/results/quality/relighting/stability.json). From the demo directory, run `node tools/quality/flicker.mjs stability src/range/renderer.js still,near,rack,steel,lights 960 180`.

## Do more flashlight rays reveal the sights?

**Keep the current shader.** The dark pistol at the end of the tour remains dark even with the five-metre cutoff removed and visibility traced to every eligible first hit. At 56.900 s, 98.2% of the 11,038 gun pixels in the sights crop had all channels below 8 out of 255 in both the live calculation and the reference.

![Dense flashlight connections at 56.9 seconds with the overhead circuits off](../demo/results/quality/weapon-return/56.900-dense.png)

The [native test](../demo/tools/quality/weapon-return.mjs) froze six poses from the 30 Hz tour. Three were aimed down the sights. For each pose we removed transient lights and particles and kept the flashlight, attached lamps and wall lights. The reference tested each of the same 128 emitted rays for a visible connection to the gun when geometrically eligible. All methods shared the first hits and vertex interpolation. This comparison isolates how the renderer connects those hits to the weapon. It cannot rule out missing higher bounces or a material response problem.

| Weapon bounce | Whole gun RMS | Sights crop RMS |
| --- | ---: | ---: |
| Removed | 0.244 | 0.041 |
| Live, 16 candidates and 5 m cutoff | 0.082 | 0.023 |
| 16 candidates without cutoff | 0.044 | 0.010 |
| Two groups of 16 without cutoff | 0.024 | 0.007 |
| Exhaustive visibility with cutoff | 0.070 | 0.021 |

Values are mean per-pose RGB errors against exhaustive visibility without the cutoff, in levels out of 255 after bloom and tone mapping, before temporal filtering. The live sights error was well below the [one-level threshold set before the run](https://github.com/monstercameron/nept/blob/72508e15bad5d387a7a0686cbc6c0f215a322440/demo/tools/quality/README.md#does-flashlight-bounce-reach-the-sights). The additional work has no demonstrated visual payoff.

The first run stopped on the sixth pose when an off-weapon value differed by one minimum half-float step. We added a discarded stationary block before measuring each pose and repeated the full test. All six then matched exactly on first-sample geometry and incident RGB outside the gun. With the flashlight off, priming with two different returns produced identical incident and display buffers at all 518,400 pixels. [Measurements](../demo/results/quality/weapon-return/metrics.json) · [Reproduction](../demo/tools/quality/README.md#does-flashlight-bounce-reach-the-sights)

## Research branches

[Next experiments in smoke lighting, robust gradient reconstruction and caustics](SCATTERING.md) covers the published evidence and the tests that could rule out each approach.

Each report links to its own experiments. The timings below come from different workloads and should only be compared within each study.

| Study | What we learned |
| --- | --- |
| [Per-patch neural steps](https://github.com/monstercameron/nept/tree/research/opus-patch-solver/research/patch_solver) | A network improved doorway accuracy at equal ray passes. Its cost consumed the speed benefit. A coarse wall-cell solve reached about 3.6× the frame rate of four exact-3 passes in this scene. |
| [Wavelet transport](https://github.com/monstercameron/nept/tree/research/opus-wavelet/research/wavelet) | With fixed walls and a moving lamp, the compressed tables took 37–38% of the two-pass cell solver’s time. Rebuilding them after geometry changes was too costly for moving props. |
| [Gradient reconstruction](https://github.com/monstercameron/nept/tree/research/opus-gradient/research/gradient) | At equal path counts, weighted reconstruction lowered doorway error from 15.1% to 3.4%. Reconstruction itself cost about as much as sampling. The network won none of eight timing tests. |
| [Specular paths and caustics](https://github.com/monstercameron/nept/tree/research/opus-manifold/research/manifold) | Reusing last frame’s paths plus a few fresh guesses helped moving lights. Tuned Newton reached the target faster than the tested neural optimizer. The smaller network remains untimed. |
| [Transport controls and shoothouse relighting](https://github.com/monstercameron/nept/tree/research/transport-controls/research/transport_controls) | A fitted table improves indirect light at fixed poses. The [range study](https://github.com/monstercameron/nept/blob/research/transport-controls/research/transport_controls/range-transfer.md) shows why that alone could not fix the target’s direct shadow. |

## Circuit mixer and lights-out test plan

**Decision after the first motion test.** Keep live lighting in the playable range. The fixed mixer was accurate enough to investigate further in a stationary room. After a crate moved, it kept lighting the floor as though the crate were still there. [Full study](https://github.com/monstercameron/nept/blob/aab0aa6297164336ec26ea4d90bffe4479ba51f2/research/transport_controls/circuit-mixer.md) · [Measurement data](https://github.com/monstercameron/nept/blob/aab0aa6297164336ec26ea4d90bffe4479ba51f2/research/transport_controls/circuit-mixer.json)

The test measured raw indirect light before display filtering. The fitted table had 6.8% error across nine held-out outages in a stationary room. After the crate moved 2.8 m, error on static surfaces within a metre of its old position reached 182% on average across four outages. At its new position the error was 80%. The two regions covered just 5.8 m² of about 2,200 m², so the room average hid the problem. A fresh solve brought those errors down to 13% and 6%. The live solver also struggled at the old position.

The mixer pass alone averaged 0.050 ms. A full rebuild of thirteen round states took roughly ten seconds. A follow-up could retain the current and next state while repairing stale regions near moved objects. Whether this saves full-frame time or reduces visible flicker remains open. The trial used one camera and one crate relocation. It did not exercise a reset transition, gunfire or broken lamps.

### Original question

Can a stored bounce field keep the room stable during a dimmer sweep, a circuit failure and a moving occluder? The [first fixed-pose experiment](https://github.com/monstercameron/nept/blob/research/transport-controls/research/transport_controls/range-transfer.md) found 14.63% indirect error on props with simple addition and 6.73% with a fitted intercept and twelve coefficients. Its lighting profile predates the revised ceiling strips. It tested binary masks at one pose. Neither result answers the motion question.

- **Storage.** For the measured 174,891 vertices, twelve 8-byte RGB half-float records with padding take 16,789,536 bytes. A constant lamp field brings the total to 18,188,664 bytes. Those are coefficient sizes. A hybrid renderer also needs visibility data, moving-object state and any correction buffers.
- **Runtime.** The [revised tour](../demo/results/quality/relighting/fixture-1080.json) spent 3.06 of 17.32 mean GPU milliseconds on gather, exchange and estimate combined. The mixer would cover part of that work. Direct visibility, reflections and most pixel shading remain. Report complete frames and switch-frame outliers alongside any faster surface pass.
- **Novelty.** Storing responses to lighting basis functions is established work. See [Sloan, Kautz and Snyder (2002)](https://doi.org/10.1145/566570.566612) and [Kristensen, Akenine-Möller and Jensen (2005)](https://doi.org/10.1145/1186822.1073334). The engineering question here is how cheaply moving geometry can invalidate and repair a local response.

### Decision criteria

1. Compare live lighting, addition and a fitted mixer on unseen continuous intensities and progressive outages. Keep the same camera, exposure, material model and direct shadow rays. Measure the first frame, settled error, worst local patch and temporal variation.
2. Move a blocker across a lit floor, then remove it. Measure the vacated shadow, the new shadow, the moving object and the unaffected room separately. Include the work of finding changed paths and refreshing stale ones.
3. Test all twelve circuits off, then reset. Subtracting the lamp-only field should leave no ceiling bounce when every circuit is off. Keep practical lamps, flashlight, muzzle flash and transient effects independent. The current tour already removes one circuit at a time. A gameplay round could reuse that state machine.
4. Advance to an interactive trial only if it improves visible switching quality without persistent ghost lighting. A fixed-room result alone cannot establish a gameplay speedup.

[Follow the research branch](https://github.com/monstercameron/nept/tree/research/transport-controls/research/transport_controls).

# Where could learned light transport steps save time?

26 December 2026 · Smoke solver measurements and research plan · [Measured shoothouse results](TRANSPORT.md)

A learned update earns a place only when the complete method reaches comparable image quality sooner on unseen inputs. Count setup, network evaluation, neighborhood construction, reconstruction and fallback work. Separate CPU and GPU results. In the smoke study a simple adjustment to previous lighting beat the learned start. We have no measurement of a change in game frame rate.

**What transfers from cloth?** [Zhou et al., Neural Deformable Optimizer](https://arxiv.org/abs/2612.31513) report a roughly 100-fold lower cloth solver residual than VBD at the same wall time. The test here borrows their idea of a shared update with short history. The cloth result measures a particular residual. It gives no numerical prediction for frame rate or image error in a lighting solver.

## 1. Multiple scattering inside moving smoke

### Final comparison across six clips

**Keep source scaling.** We chose the fastest fixed solver schedule for each starting strategy that stayed below the target across all 90 moving frames. Each cell of the table gives the mean of six clip medians in milliseconds, followed by the largest clip p95. All rows come from the [same GPU run](https://github.com/monstercameron/nept/blob/cb13a38303cba42988b4c426a63d0afc3a93eaaf/research/volume_fld/results/solve.json). Schedules were chosen retrospectively. The measured time covers solving, including the learned check, and excludes direct lighting and drawing.

| Start and solver | Under 5% error, mean / worst p95 | Under 1% error, mean / worst p95 |
| --- | ---: | ---: |
| Cold, nonlinear multigrid | 13.29 / 22.08 | 17.50 / 41.17 |
| Previous, frozen-coefficient multigrid | 5.74 / 13.88 | 11.60 / 21.13 |
| Learned, frozen-coefficient multigrid | 6.27 / 16.00 | 7.98 / 19.13 |
| Scaled previous, red-black relaxation | **2.44 / 4.57** | **3.63 / 7.12** |

At a fixed 32 red-black sweeps, the learned start cut error on the flash cutoff frame from 37.4% to 25.0%. It took two more frames to stay under 5%. Source scaling reached 4.24% immediately. The 513-parameter network helped over plain history on that frame but fell short of the simple correction.

**Image quality has a separate limit.** The [full study](https://github.com/monstercameron/nept/tree/cb13a38303cba42988b4c426a63d0afc3a93eaaf/research/volume_fld) reports 8–23% image error against path tracing even after convergence, including reference noise. The grid targets above measure error against the diffusion solution. Solving it to 1% does not guarantee an image within 1% of path tracing.

### What happens when a flash cuts out?

**Scale the old lighting before reusing it.** The simplest correction multiplies every cell by the ratio of current to previous total scattering source strength. It costs two reductions and a multiply. It cannot predict where a light moved, but it can remove much of a flash that just ended.

On the held-out `flash_off` clip (seed 9004), frame 8 removes the flash and leaves the ceiling lights on. All rows use the same red-black solver. Times are medians over the clip, including initialization. The errors compare scattered light in the volume to a double-precision solution of the same diffusion equation.

| Start | Sweeps per frame | Error on frame 8 | Error on frame 9 | Median ms |
| --- | ---: | ---: | ---: | ---: |
| Previous frame | 8 | 154% | 52.3% | 0.69 |
| Scaled previous frame | 8 | 58.9% | 30.0% | 0.78 |
| Previous frame | 32 | 37.4% | 21.1% | 2.48 |
| Scaled previous frame | 32 | **4.24%** | **0.396%** | **2.27** |
| Previous frame | 256 | 3.73% | 0.947% | 18.89 |

At 32 sweeps, scaling removed most of the error on the cutoff frame. The small timing difference at equal sweeps is within the variation observed in this run. The important saving comes from meeting the 5% target in 32 sweeps instead of 256 for this solver. The best unscaled warm start across solvers took 5.54 ms with three frozen-coefficient cycles. These comparisons pick the step count with hindsight for this one clip.

**Reference limits.** Independent evaluation of the reference residual stayed below 0.000017 on all six clips. A second solver starting from a dim field agreed to within 0.07% in scattered light on the final frames. Starting far too bright failed to converge within the same study’s iteration limits. This matters when old lighting survives a flash. We have no proof of convergence from arbitrary starting fields.

[Held-out measurements](https://github.com/monstercameron/nept/blob/6f8fedad1d570889077ddbdef4be469866e85f17/research/volume_fld/results/solve_baseline.json) · [Solver and timing code](https://github.com/monstercameron/nept/blob/6f8fedad1d570889077ddbdef4be469866e85f17/research/volume_fld/bench.py) · [Training settings](https://github.com/monstercameron/nept/blob/6f8fedad1d570889077ddbdef4be469866e85f17/research/volume_fld/results/tune.json)

### Why compare these methods?

**First solver check.** The [CUDA probe](https://github.com/monstercameron/nept/blob/58c8af9e72ce6e1603efca53d0baca08588a21c6/research/volume_fld/probe.py) tested one cold frame each of thick, thin and clearing smoke from the training set. A red-black sweep took about 0.07 ms and a multigrid V-cycle took about 2–3 ms. At those rates one cycle needs to replace roughly 29–43 sweeps to break even. These preliminary timings exclude light generation and drawing the volume.

The fully nonlinear multigrid iteration stalled on these probes. Freezing the diffusion coefficients during each V-cycle and updating them between cycles gave a convergent reference in double precision. Compare methods at the same error across moving frames before choosing a winner.

### Smoke tuning results

**Reusing last frame changed which solver was cheapest.** The table takes the first tested step count under 5% worst error for each tuned setting. It covers four training clips, seed 101, frames 1 through 4 after a common converged opening frame. Times are median solver costs on an RTX Spark N1X. Each warm run carries its own approximate field forward. Each cold run discards it.

| Solver | Start | Steps | Worst scattered-light error | Median ms |
| --- | --- | ---: | ---: | ---: |
| Red-black relaxation | Previous frame | 8 sweeps | 4.02% | 0.62 |
| Nonlinear multigrid | Previous frame | 1 cycle | 2.10% | 2.12 |
| Frozen coefficients | Previous frame | 1 cycle | 2.77% | 1.86 |
| Red-black relaxation | Cold | 256 sweeps | 4.99% | 19.43 |
| Nonlinear multigrid | Cold | 3 cycles | 3.64% | 6.69 |
| Frozen coefficients | Cold | 8 cycles | 2.89% | 14.32 |

The nonlinear method can reach a loose tolerance even when it stalls at a tighter one. The training clip called `flash_off` switches the light at frame 8, **after the tuning window**. The 0.62 ms result therefore says nothing about flash recovery. These measurements exclude the neural correction, direct light and view integration.

### Testing moving smoke

**Where learning enters.** The prototype tests a correction to the previous frame once per cell at the start of the solve. It trains against converged fields. NeDO’s repeated, energy-trained update remains a separate question. The correction has to save more time in subsequent sweeps than it costs to compute features, evaluate the network and check the residual. A lower residual alone cannot establish a better image.

**Can one setting handle the whole sequence?** Choosing the best solver and step count separately for each clip assumes advance knowledge of the next lighting change. As a second check, use one solver and step count across all six clips for each initialization strategy. Include all 15 moving frames per clip, especially frame 8 when the flash cuts out. Exclude the common initial reference frame.

1. Measure the relative L2 error of scattered light in the grid against the converged diffusion solution. The two targets are 5% and 1%. Require the worst of 90 moving frames to fall strictly below the target because saved errors are rounded. Reject incomplete data and require every larger tested step count of the same solver to pass too.
2. Among passing schedules, compare the mean of the six median solve times, giving every clip equal weight. Also report the largest clip p95 and the frame with the worst error. A failed schedule cannot win on time.
3. This comparison still selects a schedule after seeing results. A deployment test would freeze the schedule and replay new trajectories. Report image error against path tracing separately.

All six [comparison tests](test_smoke_budget.py) passed. From the research folder, run `python -m unittest test_smoke_budget` and `python smoke_budget.py path/to/solve.json` using the final run above. The [comparison script](smoke_budget.py) also accepts the earlier classical-only data. Keep all methods in a comparison from the same run. The flash recovery count is zero when frame 8 and every later frame stay below 5%. A return above the threshold restarts the count.

**Why start here.** The range already computes [ceiling light shafts and distance haze](../demo/src/range/range.wgsl). Its old smoke shader also picked up the color of whichever surface appeared behind each puff. We tested a smaller change to remove this dependency while leaving multiple scattering as a separate research problem.

**What to solve.** For fixed optical properties, the underlying radiative transfer equation is linear in radiance. Flux-limited diffusion (FLD) introduces a nonlinear approximation by adjusting the diffusion coefficient with the local field and its gradient. It loses directional information. Keep the narrow flashlight beam and single scattering on a directional path. Use FLD for diffuse multiple scattering where a cloud is optically thick enough to warrant it. Do not assume a training energy exists. A smaller equation residual can still give a worse picture.

- The test volume spans 12 × 4 × 24 metres with 48 × 16 × 96 cells, or 73,728 unknowns per scalar channel. Each cell is 25 cm across. Check a denser local grid around the plume before drawing conclusions about small muzzle puffs.
- Compare relaxed red-black iterations, nonlinear multigrid using the full approximation scheme, and a shared cell update conditioned on current and previous residuals and the previous step. Include a tuned constant update. Use the same discretization and boundary conditions. Check that empty air and an extinguished source cannot create light.
- Separate **solver error** against the converged discrete FLD solution from **image error** against an independently integrated volumetric reference. Compare single scattering alone, especially through thin haze. Check for light leaks across walls, camera-dependent color, lag after a flash and missing bright features.
- Split by plume and source trajectory. Test dense clouds, sparse haze, sharp transitions, a source switching off and a previously empty region filling with smoke. Report cold and warm starts and time to matched error. Drop the learned update if it loses to multigrid. If the converged approximation makes the image worse, reconsider the approximation itself.

**Evidence.** [Koerner et al. (2014), sections 6–7](https://arxiv.org/pdf/1403.8105#page=9) measured the full pipeline including source generation and ray marching. Their fluid example took 0.7 seconds on a GTX TITAN. They suggested nonlinear multigrid. [Song, Liu and Zhang (2026), sections 4–5](https://arxiv.org/pdf/2604.23265#page=16) tested learned preconditioning of a different transport discretization on a 32 × 32 domain with four discrete directions. Figure 5 shows roughly an order of magnitude fewer GMRES iterations than block Jacobi in the diffusion regime. The paper reports poor generalization in transport and interface regimes. That figure cannot predict 3D FLD frame time. [Deep Scattering (2017)](https://arxiv.org/abs/1709.05418) already demonstrated learned prediction of cloud radiance.

### A closer visual comparison for the range

The [particle shader](../demo/src/range/transients.wgsl) now evaluates light at the center of each drifting puff or blast cloud. [Direct lighting](../demo/src/range/transport.wgsl) uses two fixed visibility rays per nearby active strip, the modeled lamps and the flashlight. Short-lived sources also check the pulse shadow map. Flame emission stays separate. The vertex shader repeats the calculation at each corner and passes one color across the quad. This approximation can miss a shadow crossing part of a large cloud.

The [native WebGPU probe](../demo/tools/quality/smoke-light.mjs) holds age, seed, depth and geometry fixed on a 64 × 64 quad. It compares linear premultiplied RGB before blending, so the background showing through transparent smoke cannot explain the difference. The probe supplies a controlled visibility function and a synthetic pulse depth map. Lamps and flashlight are disabled in this test.

| Change over 2,200 covered pixels | [Previous shader](https://github.com/monstercameron/nept/blob/94e73e7/demo/src/range/transients.wgsl) RMS | Puff-center lighting RMS |
| --- | ---: | ---: |
| Red background switched to blue | 0.0450 | 0 |
| Nearby flash enabled | 0.0544 | 0.0544 |
| One overhead circuit enabled | Unmeasured | 0.0458 |

Opacity stayed identical. With both sources blocked the new smoke contribution was zero, as it was with all lights off. Run `node demo/tools/quality/smoke-light.mjs --strict` from the repository root. From `demo`, run `node tools/range-proof.mjs smoke` for paired 1280 × 720 captures of the same interactive shot with and without muzzle smoke. In one capture 140 ms after firing, the differences were confined to a 177 × 106 region around the muzzle. Particle positions vary between runs. The separate `bench cleared` shadow check passed with a 27.45-level signal and a 0.47-level residual at frame eight. These checks cover direct lighting and visibility. They do not measure frame time or validate multiple scattering.

For a small puff, a cheaper comparison is [six-way lighting](https://unity.com/blog/engine-platform/realistic-smoke-with-6-way-lighting-in-vfx-graph). Each puff stores its appearance when lit from six directions. At runtime, combine those responses using the actual light direction. [Li et al. (2026), pp. 6 and 8](https://arxiv.org/pdf/2604.03748#page=6) predict the maps from a camera-dependent volume pass. At 512 × 512 they report 2 ms to build the guide, 1.2 ms for inference, under 0.3 ms to draw, and an additional 0.8 ms for object shadows. They time fluid simulation separately and describe failures on unfamiliar shadows. Their single-bounce training setup and approximate external shadows make this a visual baseline. Compare moving occluders and changing light directions against a multiple-scattering reference before inferring transport accuracy.

### Keeping moving smoke out of the wall’s history

The [display filter](../demo/src/range/resolve.wgsl) can keep 97.8% of the previous image at a stationary pixel. Smoke is drawn after geometry, so a puff in front of a wall inherits the wall's zero velocity. A changing flash can reset that history for a moment. A puff moving on its own can disappear into the average and leave a trail.

The [particle blend](../demo/src/range/renderer.js) now stores the fraction of visible background in the existing HDR alpha channel. Each layer multiplies it by one minus opacity. When either coverage sample obscures more than about 0.4% of the background, the [finish pass](../demo/src/range/range.wgsl) flags the pixel. The temporal filter uses its current color and records zero prior samples, so the background can return immediately on the next frame. Pressure fronts that displace the image by more than a quarter pixel in either axis also set the flag.

The [paired native test](../demo/tools/quality/particle-history.mjs) replays a stationary 640 × 360 view with and without a drifting puff. It compares the puff’s contribution before and after temporal filtering, in RGB RMS levels on a 0–255 scale. The baseline disables the coverage flag. After 56 warmup frames, the puff moves for 12 frames and is then removed. The union of the affected pixels covers 4,079 pixels.

| Measurement | Default before | Default with flag | Hand-written before | Hand-written with flag |
| --- | ---: | ---: | ---: | ---: |
| Error on arrival | 63.15 | 2.11 | 57.29 | 1.13 |
| Error across all 12 frames | 46.27 | 1.97 | 42.32 | 0.76 |
| Residual on first clear frame | 6.66 | 1.46 | 12.04 | 0.69 |
| Residual on eighth clear frame | 5.65 | 0.65 | 10.24 | 0.64 |

The side regions were unchanged in both runs. Rejected pixels lose temporal noise reduction, which can expose noise on the underlying surface or on persistent decals. Additive sparks have zero opacity and rely on existing flash handling. The test measures the response to one puff, excluding lens effects and camera motion. The [reproduction guide](../demo/tools/quality/README.md#does-moving-smoke-leave-a-trail) gives both commands.

A separate 60-second native tour at 1280 × 720 with 30 simulation frames per second and motion blur completed 1,801 frames including reset. It hit all 29 targets including both fabric shots. This verifies gameplay with the new filter. It does not establish a frame-rate gain.

### Can the flame light the bench before the cylinder explodes?

The flame in both views is identical. The right image adds one warm light attached to the moving puncture, with a 2.25 m reach, a shadow map and a first bounce. All twelve ceiling circuits and the flashlight are off. The existing wall and bench lamps stay on. Look at the wood, bottle necks, shadow behind the cylinder and the left edge of the pistol.

| Flame particles alone | Same particles with direct and reflected light |
| --- | --- |
| ![Flame with a dark bench](../demo/results/quality/fuel-light/baseline.png) | ![Flame lighting the bench and casting a shadow](../demo/results/quality/fuel-light/bounce.png) |

The [960 × 540 native probe](../demo/tools/quality/fuel-light.mjs) renders the pair again with bounce disabled. It measures the first coverage sample in linear HDR before bloom and grading. Excluding the gun and tank, 22,083 of 61,106 nearby pixels gained warm direct light. An additional indirect contribution appeared at 20,706 nearby pixels. These sets can overlap. No direct red or blue change appeared at the 303,920 distant pixels. None of 10,143 pixels well inside the independently traced cylinder shadow gained more than 0.005 red from the direct source. The test excludes the soft boundary. [Raw counts](../demo/results/quality/fuel-light/metrics.json) · [Reproduction](../demo/tools/quality/README.md#does-a-burning-cylinder-light-its-surroundings)

The source ramps up over 50 ms and ends at detonation. The plume emits 120 particles per second with a separate random sequence, so changing the display rate does not change recoil. Tests cover the same launch velocities at 30, 60, 120 and 240 Hz, rotation of the puncture, secondary ignition, reset and all fifteen simultaneous light slots. Color, brightness, buoyancy and reach are artistic choices.

### Do small objects follow the light?

Chips, casings and grenades used to take their color from the surface behind them. They now sample light at their own world positions. The renderer approximates the main direction by weighting the incoming directions by luminance. Opposing lights can cancel in this average. A single direction cannot reproduce multiple highlights.

The [controlled WebGPU test](../demo/tools/quality/smoke-light.mjs) changed the background from red to blue and measured zero change in the isolated color of smoke, chips, cases and grenades. All four responded to an unobstructed flash and a ceiling strip and went dark with both sources blocked. Moving the emitter across the case moved the center of red light from −3.60 to +3.60 pixels. The grenade changed from −4.20 to +6.50 pixels. Both displayed round silhouettes when viewed along their axes.

The 60-second 1280 × 720 native replay used 30 simulation frames per second, motion blur and 3,600 cloth steps. It drew 1,801 frames including reset, with 29 hits in 29 shots including both cloth shots. Across [1,770 timed frames](../demo/results/quality/fuel-light/gpu.json) the median GPU span was 6.29 ms and p95 was 9.50 ms. A separate untimed replay captured the frames for inspection. This is one machine at 720p. It cannot establish the incremental cost of the changes or browser FPS.

## 2. Robust reconstruction from image gradients

[Initial implementation and test plan](https://github.com/monstercameron/nept/tree/463b8359157a9bbf1cda9887b91420e5e3e3d670/research/gradient/l1) · Untimed at this checkpoint. Give the faster solver any spare time for additional light samples. Compare the resulting images as well as convergence to each solver’s objective.

**Timing boundary.** The initial [benchmark](https://github.com/monstercameron/nept/blob/463b8359157a9bbf1cda9887b91420e5e3e3d670/research/gradient/l1/race.py) adds GPU sampling and reconstruction times. It builds variance weights on the CPU and uploads them outside that measurement. Include those costs before drawing conclusions about end-to-end speed, especially when comparing fixed and variance weights.

The [earlier weighted L2 study](https://github.com/monstercameron/nept/tree/research/opus-gradient/research/gradient) found that the network was never fastest in eight tests. L1 penalizes large gradient errors less aggressively than squared error, so it may handle rare bright outliers differently.

[Wang et al. (2026), page 8](https://projects.shuangz.com/ReSTIR-GDPT-eg26/ReSTIR-GDPT-eg26.pdf#page=8) report 300 ms for L1 reconstruction and 11 ms for L2 at 1080p on an RTX 5090. Their equal-time comparison against the primal baseline charges L2 timing. [Josse et al. (2025)](https://joeylitalien.com/publications/ank) also studied learned kernels for gradient rendering. Test robust primal-dual or reweighted multigrid methods against variance-weighted L2 at equal total time. Inspect isolated fireflies, thin bright lines and temporal lag. Only pursue a learned step if the robust objective produces a visible advantage.

## 3. Moving photons to reduce noise in caustics

[Can the released cloth network improve caustics?](PHOTONS.md) The frozen weights reduced crowding but degraded all four fresh images. Even with a displacement limit, 3.7% of the light crossed a known edge, above the 0.5% limit. We stopped this variant.

[Initial implementation and test plan](https://github.com/monstercameron/nept/tree/cb626023f6b58686d32d964941cd70618f9af49f/research/photon_relaxation) · Untimed at this checkpoint. The study reserves independent sequences for final confirmation. Charging multiple relaxation steps as one is a hypothetical screening test only. All timing claims must include the actual work.

[Spencer and Jones (2013)](https://doi.org/10.1145/2421636.2421643) already move photons to improve density estimates. [Benoist et al. (2026)](https://justinbenoist.github.io/publications/nppm.html) learn progressive photon reconstruction. Here the question is whether learned displacements preserve a narrow moving band of focused light at lower cost than tuned relaxation or direct density estimation. Compare equal photon budgets and include neighbor search. Measure integrated flux, peak position, width, contrast and time stability. Reject smoother results if they widen or displace the caustic.

## 4. Defer learned path guiding

[Derevyannykh](https://arxiv.org/abs/2112.09728) reports eight parameters per pixel and less than 1.5 ms for guiding at 1080p on an RTX 2070. That is a useful baseline for a path tracer. The range gathers diffuse links at surface vertices and reuses them, so a screen-space guide is not a direct replacement. First demonstrate that guiding those particular rays saves more time than storing, updating and sampling the guide.

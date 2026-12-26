# NePT WebGPU research log

## 2026-12-26 — First interactive port

The question for this pass was whether the trained NePT models could run in-browser on triangle scenes with a freely moving camera. The original Python and CUDA experiments remain separate.

### Pipeline

1. Three.js builds four procedural scenes and loads Stanford Dragon from PLY and Sponza from glTF. Mesh flattening transforms positions and normals to world space. A median-split BVH uses escape indices for stackless traversal. A separate subtree translates one moving group.
2. The compute pass gathers area-light visibility and hemisphere samples per selected vertex. Secondary hits read previous-frame diffuse radiance. The first frame ignores stale cache entries. Each observation uses five samples, reduced to two above 80,000 vertices. Four full frames initialize the cache. Each following frame refreshes one of ten vertex phases.
3. The patch MLP predicts two coefficients for the observed slope and a neighborhood estimate per color channel. The neighborhood uses up to four compatible samples in the same vertex block, with material, normal and distance checks. Extrapolation is capped at 15% of the observed channel value.
4. Rasterization writes position, normal, lit color and base color buffers. Glossy reflections trace a rotating sample pattern against the triangle trees. The reconstruction MLP blends fresh, local, wider and reprojected color. Reprojection checks previous position, material ID and motion. Sharp mirrors bypass reconstruction.
5. The reference skips the cache passes. It shares rasterized visibility and traces secondary paths independently. Camera or object motion resets the average. After 1024 frames, history uses a rolling weight of 1/1024.

### Network verification

The diffuse network has layers 9 → 16 → 8 → 2 and 314 parameters. The two reflection networks each have layers 12 → 16 → 8 → 4 and 380 parameters. Orbital bay uses the Bay weights. The other scenes use the Cornell reflection weights. No browser retraining occurred.

The exporter records source hashes and 12 seeded PyTorch examples per model. Startup dispatches the generated WGSL on all 36 inputs and rejects absolute errors of 0.0001 or more. Maximum errors on the NVIDIA adapter were 1.19e-7 for diffuse, 1.49e-7 for Cornell and 4.17e-7 for Bay. This checks inference arithmetic only. The mesh neighborhood, motion features and reflection statistics differ from the CUDA inputs. The lamp is stationary, so its turn feature is zero.

### Smoke measurements

Built-in browser, NVIDIA WebGPU, Cornell studio, 45,332 triangles, 1920 × 1080, default camera and exposure 0.91. Half pattern where applicable. Motion enabled except for the automatically paused reference. After roughly 2.1 seconds of settling per mode, four live readings were taken about 600 ms apart. FPS uses a half-second counter. The asynchronous timestamp readback can repeat between readings.

| Mode | Observed FPS | GPU time in ms |
| --- | ---: | ---: |
| NePT neural | 100–104 | 8.39–8.98 |
| Fixed blend | 104–120 | 7.86–8.59 |
| Full sampling | 92–96 | 9.96–10.94 |
| Screen-space | 120 | 1.84–3.21 |
| Path reference | 8–11 | 103.22–104.07 |

The hybrid approach cleared 60 FPS in this brief Cornell check. Fixed blending was at least as fast here. The path reference accumulates noisy samples, so the gap does not establish a neural speedup or equal image quality. The reflective Dragon is a much heavier traversal case. Sponza uses diffuse materials and exercises texture lookup and mesh scale.

### Validation and limits

Inspected all six scenes and exercised the renderer and view selectors. Verified that reference accumulation advances and motion resumes on exit. Node tests cover BVH leaf ranges and transformed geometry, checkpoint layout and fixture reconstruction, and Sponza buffers. The production build succeeded.

Remaining research questions include quality at identical frame budgets, temporal stability under disocclusion, generalization to independently held-out scenes and repeatability across GPUs. A controlled run should replay the same camera and object sequence, compare against converged images with matching materials and lighting, and report frame-time distributions with and without the learned predictors.

## 2026-12-26 — Temporal anti-aliasing and reflection denoising

Added a separate pair of floating-point display history textures. The neural predictor still consumes the original reconstruction. A centered eight-frame sequence shifts raster samples with reduced offsets when an object moves. Camera motion supplies its own sample variation. The resolve projects the same surface into both camera poses, compensates for rigid translation and rejects invalid history. Moving views clamp history against a local color range. Stationary views can average across silhouette changes. The denoiser gathers compatible neighbors on glossy surfaces using normal, plane, material and color differences. Moving metal uses the temporal path alone to avoid widening bright details. Reference and diagnostic views bypass both passes. GPU backpressure no longer discards elapsed animation time.

The native Dawn harness ran NePT neural with half reflection sampling on the NVIDIA adapter, with 80 warmup frames and 48 consecutive image differences per mode. Each run used the same animation times and seeds. The saved checks require a reduction in both mean absolute display luminance change and the fraction of pixels with a change above 5 levels out of 255.

| Scene | Off | TAA | TAA + denoise | Large changes, Off → combined |
| --- | ---: | ---: | ---: | ---: |
| Cornell 1080p, still | 0.436 | 0.132 | 0.083 | 0.637% → 0.005% |
| Cornell 1080p, object moving | 0.448 | 0.142 | 0.114 | 0.642% → 0.053% |
| Orbital bay 540p, ships moving | 0.740 | 0.627 | 0.608 | 1.660% → 1.601% |

The initial moving Orbital bay run increased the share of large changes to 2.125%. Reduced sampling offsets and less history on moving reflections helped. Skipping the spatial blur on translating metal brought both measures below baseline. These are tuning scenes. Real motion contributes to frame differences. Less variation can also come from blur. On stationary Cornell the mean horizontal luminance gradient dropped from 0.817 to 0.726. A matched, converged reference and independently tested motion paths are needed to establish detail retention and ghosting behavior.

The browser tab at fit resolution fell below the live 60 FPS target during verification. Native timing varied widely while the interactive viewer was running, so this run does not isolate the filter cost. Five Node tests and the production build passed. The Render checks panel distinguishes saved image results from live network parity and submitted frame rate.

## 2026-12-26 — Range 20 and dynamic shadows

Ported the local neon-3d shoothouse into the WebGPU project. The exported meshes, texture atlas, viewmodel animation, banner rest geometry and sound clips are local. Three.js provides transforms and CPU ray intersections for scoring. The range uses a separate NePT-only renderer. A stackless triangle hierarchy for each rigid group remains fixed while the top-level world bounds update with the simulated motion. The skinned first-person mesh receives lighting but does not block secondary rays.

After four warmup frames, each frame refreshes one of ten vertex subsets. A refresh tests light visibility and samples two hemisphere directions against the previous solved illumination. The 314-parameter network predicts changes between refreshes. Short flashes are evaluated separately. Primary rasterization stores visible positions, normals, materials and cached illumination. The 380-parameter network blends sparse glossy rays with local samples and reprojected history. The live browser maximum absolute differences from the two model fixtures were 1.19e-7 and 1.49e-7 respectively. This checks inference parity only.

A large triangle can have lit vertices even when a small object blocks the light halfway across it. To capture that missing shadow, the ray pass now samples one pixel per rotating 2×2 block on upward-facing surfaces below two metres in scene coordinates. It jitters a point on a nearby strip light, then tests the live triangle hierarchy out to that point. Ray alpha records missing, visible or blocked samples. The reflection network still receives a binary sample flag. A 5×5 neighborhood rejects unrelated surfaces by object, normal and plane separation. Reprojected shadow history loses weight when visibility changes. The composite attenuates up to 82% of diffuse illumination, preserving reflections and emission. Emissive surfaces now use their emitted radiance without adding cached irradiance.

The shadow strength is a visual approximation. It applies one fixture's visibility to a share of combined irradiance. There can be discontinuities where the selected fixture changes. Vertical surfaces still rely on the original lighting cache. The extra shadow filter is analytic. This experiment does not measure a neural speedup or the cost of shadows in isolation.

### Repeatable GPU check

Run `node tools/range-proof.mjs bench cleared` with the dependencies in the README. The camera stays at (1.7, 0.278, 3.83) with pitch 0.52 radians. Render 24 frames at 1280×720, hide the green bottle (group 11) and render eight more frames retaining history. Pillow measures mean display luma on the wood outside the bottle silhouette, with a control on the same plank.

| Pixel rectangle, exclusive upper bounds | Bottle present | Bottle removed |
| --- | ---: | ---: |
| Shadow (370, 416) to (408, 427) | 33.65 | 99.63 |
| Control (292, 416) to (330, 427) | 90.77 | 90.44 |

The regression requires an increase of at least 30 levels in the shadow and a change of at most 8 in the control. Both passed. Visual checks also covered the starting position and a view downrange. All nine Node tests and the production build passed.

## 2026-12-26 — Learning the shadow filter

The original 314-parameter irradiance predictor and 380-parameter reflection blender were each trained for 1,600 steps on the Cornell setup. Neither controlled shadow reconstruction. I kept both checkpoints unchanged and added an 8 → 12 → 4 → 2 network with 170 parameters. It chooses the mix of wide and tight spatial visibility estimates, then the amount of reprojected history to retain. ReLU hidden layers and sigmoid gates bound the result. The recurrent variant uses the same gate inputs for light and dark polarities, encodes startup age and caps history at 94%. It feeds the resulting shadow back through the existing history texture. No additional runtime ray budget or forward pass is involved.

### Training and selection

The native WebGPU recorder sampled visible receivers in 12 training paths at 512×288. Reference visibility integrates a 4×4 grid over the same strip footprint. One-step training used 6,403,368 records and batches of 8,192. The recurrent run sampled 983,040 tracks with replacement from the full frame sequences, following reprojected pixel indices backwards and masking invalid history. Batches of 2,048 tracks were unrolled through 12 estimates. The geometry, light assignments and ray patterns stayed fixed across model evaluations. The three training runs used seed 1207 and 16,000 AdamW steps each. The recurrent run took about 597 seconds on the RTX Spark N1X including data assembly.

Three validation paths replayed each filter with its own history. All values below are visibility RMSE, pooled over receiver pixels. The original rule scored 0.11977. Simple running averaging capped at 90% history scored 0.12073.

| Network | 1,600 steps | 16,000 steps |
| --- | ---: | ---: |
| One-step 8 → 12 → 4 → 2 | 0.13030 | 0.13320 |
| One-step 8 → 16 → 8 → 2 | 0.13293 | 0.15273 |
| Sequence 8 → 12 → 4 → 2 | 0.11533 | 0.11429 |

Lowest validation RMSE was 0.11423 at 12,000 steps. This checkpoint ships in src/range/shadow.json. Its maximum native WGSL fixture error was 7.45e-8. Single-step validation on recorded histories missed the error buildup during live feedback. Multiple changes separate the sequence and single-step variants, so the result does not isolate backpropagation through time from the input changes or the history cap.

### Five additional camera paths

Each test used 35 frames in total at 768×432. A separate render substituted a dense 8×8 visibility grid per eligible receiver. The RGB metric compares final 8-bit outputs over all pixels, keeping every other effect the same. All paths are from the same range. One test path guided the extra history rejection logic after bottle removal. Independent scenes and a new set of removal events remain to be tested.

| Filter | Shadow RMSE | RGB RMSE | First-frame error on former bottle shadow, mean absolute RGB |
| --- | ---: | ---: | ---: |
| Original | 0.09964 | 3.174 | 18.38 |
| Fixed averaging | 0.10056 | 3.188 | 54.56 |
| Recurrent, 1,600 | 0.09059 | 2.899 | 27.34 |
| Recurrent, 12,000 | 0.08893 | 2.867 | 30.31 |
| Recurrent, 16,000 | 0.08895 | 2.868 | 30.80 |
| Original with local rejection | 0.09986 | 3.183 | 10.70 |
| Deployed 12,000 with local rejection | 0.08901 | 2.861 | 10.70 |

When a prop disappears or respawns, the hierarchy refit saves the affected world bounds. A conservative cone from a receiver to the strip tests that region for one frame and rejects stale shadows locally. This geometric fix accounts for the faster clearing. The deployed combination reduced overall shadow RMSE by 10.7% and RGB RMSE by 9.9% relative to the original rule. RGB RMSE rose from 2.941 to 3.077 on the second path. Extending training from 1,600 to 12,000 reduced shadow RMSE by another 1.8% with local rejection off.

### Timing and checks

Two synchronized native runs per variant at 1280×720 used opposite run orders. Each run covered five paths with 16 warmup and 60 measured frames per path, including simulation and a queue completion wait after each frame. No teacher, capture or readback was active. Across 600 frames per configuration, pooled median times were 32.07 ms original and 28.10 ms deployed. The respective 95th percentiles were 91.00 and 77.89 ms. Load varied, and this timing includes host scheduling. Neither browser FPS nor an isolated neural inference speedup follows from it. Ten Node tests, the production build and the native bottle-removal regression passed. Raw timing samples, training curves and per-path scores are in results/shadows. See README for the study runner.

## 2026-12-26 — Optimizing the NePT shoothouse

GPU timestamps pointed to the screen ray pass and lighting gather. I saved an instrumented copy before changing the renderer. The optimized version still traces the same rotating screen samples and refreshes the same vertex subset. The display resolution, light sources, bounce sampling, reflections and effects are unchanged.

- Store one sample per 2×2 block in a compact target and derive its full-resolution coordinate from the rotating phase. Reconstruction visits only the four, six or nine possible samples in a 5×5 neighborhood. At 1920×1080 this saves about 11.9 MiB of ray storage. A separate test exercised the partial blocks at 641×361.
- After warmup, compact the lighting dispatch to one thread per active vertex. A visibility toggle forces a full dispatch with the original per-vertex check so newly visible objects get valid lighting immediately. Cache texture views across frames.
- Use 12-bin surface area splits within rigid meshes and precompute ray intersection operands in leaf order. This trades about 1.9 MiB of extra triangle storage for fewer dependent reads. Reordering traversal can change which overlapping triangle wins a nearly equal hit.
- Skip shadow inference when all candidate values agree. Prune hidden units that never activated across 336 recorded training frames. The 8 → 7 → 3 → 2 network has 95 parameters, down from 170. Both contain the weights from step 12,000. The original illumination and glossy networks are unchanged. Pruning is empirical and has no guarantee on unseen inputs.

### Paired native results

The RTX Spark N1X ran both renderers in one process, reversing order each repetition. Four repetitions covered three paths with 16 warmup and 42 measured frames each. There were 504 timed frames per version at 1920×1080. Each batch waited for the queue every six frames. GPU spans run from the beginning of gather to the end of finish and include scheduling gaps. Pass medians are quantized and do not add up to the overall median. The batch clock includes simulation, submission and waits. These native results exclude the browser compositor, HUD and presentation. Other GPU workloads can affect both measures.

| Metric | Previous | Optimized |
| --- | ---: | ---: |
| Median GPU span | 15.335 ms | 5.439 ms |
| 95th percentile GPU span | 34.079 ms | 18.350 ms |
| GPU spans above 16.67 ms | 184 | 28 |
| Mean batch time per frame | 19.769 ms | 8.362 ms |
| Median gather | 1.638 ms | 0.459 ms |
| Median screen trace | 8.126 ms | 0.786 ms |
| Median reconstruction | 0.852 ms | 0.459 ms |

The four matched 1080p captures covered the starting view, bottle removal, a moving view and muzzle flash. Whole-image RGB RMSE versus the original ranged from 0.049 to 0.152 on a 0–255 scale, with a maximum channel change of five. Firing was captured for image comparison outside the timing loop.

Holding the optimized renderer fixed, pruning alone changed six of 34,836,480 RGB values by one level on 35 test frames at 768×432. Shadow RMSE versus the 64-ray reference was 0.0890091. Full-image RMSE against that reference was 2.86103 versus 2.86068 before optimization. Most of the timing improvement came from traversal and scheduling. There is no isolated timing claim for pruning.

The native bottle check passed, with wood brightness rising from 33.65 to 100.66 and the control changing by less than 0.1. All ten tests and the production build passed. The saved profile, summary and reference comparisons are in results/optimization.

## 2026-12-26 — Stabilizing the range

The shoothouse had temporal reflection and shadow prediction but lacked final display history. Rotating the ray pattern produced noticeable changes on the floor and highlights. The new pipeline keeps the camera projection fixed. It tracks each visible surface through both camera poses, previous rigid transforms and both interpolated skeleton poses for the animated weapon. Octahedral normal encoding frees two half-float channels for velocity within the four existing G-buffer targets. Roughness moves into the lighting attachment, with negative values reserved for emissive surfaces.

Ray offsets advance through a low-discrepancy sequence with a per-cell scramble. Missing glossy samples can retain valid, nearly stationary history. The display resolve filters the tone-mapped image separately from all three networks. It checks visibility, caster changes and light impulses, uses sharper history sampling during motion and clips that history to local color bounds. A fixed-projection spatial anti-aliasing pass smooths edges after accumulation. The final sharpening does not feed back into history. Material changes add a broad rough specular approximation from the NePT illumination, use emission consistently in secondary rays, reduce haze and roll off highlight saturation. No forward lighting path was added.

### Stability and timing

Native WebGPU readback used 960×540, 80 warmup frames and 48 consecutive frame differences per scenario. Brightness uses display luma on a 0–255 scale. The still case fixes the scene clock and camera while all ray sampling and cache updates continue. The active case advances simulation by 1/60 second per frame. The pan case also rotates the camera. All three use the same starting view.

| Measurement | Earlier | Stabilized |
| --- | ---: | ---: |
| Still mean absolute change | 0.24096 | 0.01428 |
| Still pixels changing by over five levels | 0.5923% | 0.0140% |
| Still lower third mean absolute change | 0.48939 | 0.02255 |
| Active mean absolute change | 0.65710 | 0.37281 |
| Pan mean absolute change | 7.27732 | 6.52663 |
| Still horizontal luma gradient | 5.623 | 5.534 |
| Pan horizontal luma gradient | 5.709 | 5.047 |

Still-frame variation fell 94.1%. Real motion contributes to the other two differences. The gradient drop during pans suggests some detail loss remains. Color and contrast also changed, so these results cannot isolate the filter from the material adjustments. The initial bilinear resolve reduced the pan gradient to 3.836. Sharper reprojection and less blending on moving edges recovered much of it. History can still lag in changing reflections.

The paired 1080p profile used 432 measured frames per variant over three paths in alternating order. Native median GPU span went from 5.177 to 6.029 ms. The 95th percentile went from 24.117 to 24.379 ms. 90 of 432 stabilized frames exceeded 16.67 ms, up from 63. This includes scheduling gaps and excludes browser presentation. Three extra RGBA16F display targets require about 47.5 MiB at 1080p.

A continuous 230-frame run exercised aim, shooting, reload and round reset. The bottle shadow regression passed, rising from 38.65 to 107.88 while the control changed by 1.35 levels. The native shadow probe compiled. Ten Node tests and the production build passed. The stability measurements, 1080p profile and comparison frames are stored under results/stability.

## 2026-12-26 — Fixed camera samples and motion tests

I added a native diagnostic renderer that retains the NePT vertex solver but replaces the sparse reflection and shadow estimates with dense integration. For each output pixel it shades a 3 × 3 grid, with a 6 × 6 light grid per eligible surface sample and 36 glossy directions on reflective surfaces. Each subpixel is tone mapped before averaging. There is no display history in the target. The target shares lighting, geometry, texture maps, vertex updates and shading approximations with the application. It measures reconstruction against denser NePT sampling. It cannot establish physically correct lighting. Higher rendering resolution also changes the footprint of screen-space bloom, contact occlusion and material mip levels.

The experiment uses 48 lead-in frames followed by 36 synchronized frames on each of eight development paths. The paths include still views, camera rotation, translation, sight animation, an object removal and a shot. Twenty-four other paths are reserved for training, and another eight for acceptance. Measurements below are averages of the per-clip metrics. Temporal error is the RMS first difference of the luma residual between synchronized images. It discounts intentional motion. Detail is the ratio of mean absolute horizontal luma differences to the target. A value near one can also arise from noise, so I checked it alongside error at high contrast edges and inspected moving crops.

| 768 × 432 variant | RGB RMSE ↓ | Temporal ↓ | Edge ↓ | Detail |
| --- | ---: | ---: | ---: | ---: |
| Earlier renderer | 8.986 | 5.355 | 23.526 | 0.869 |
| Four changing camera offsets | 10.912 | 8.774 | 24.820 | 1.049 |
| Four hardware coverage samples, shared shading | 7.678 | 4.875 | 21.272 | 1.023 |
| 1.5 times the width and height | 7.014 | 4.721 | 19.085 | 0.907 |
| Four shaded samples sharing sparse rays | 6.322 | 4.005 | 14.844 | 0.991 |
| Two fixed samples with revised history | 6.412 | 4.316 | 17.581 | 0.975 |
| Same, one secondary ray field per pixel | 6.388 | 4.156 | 17.539 | 0.975 |
| Entire earlier renderer at double dimensions, averaged | 5.015 | 3.197 | 11.638 | 0.969 |

The initial changing-camera prototype left trails on moving targets. I retained fixed offsets of −¼ and +¼ pixel on both axes, with a separate depth and material evaluation at each. Both planes share sparse ray reconstruction and NePT lighting. They feed an averaged glow pass and separate display curves. Compensation for the sample offset keeps the measured velocity at zero for a stationary surface. The temporal filter gives moving high-contrast edges less history.

| 1920 × 1080 development result | Earlier | Fixed pair |
| --- | ---: | ---: |
| RGB RMSE | 6.706 | 5.126 |
| Temporal error | 4.533 | 3.757 |
| Edge error | 19.894 | 15.144 |
| Detail ratio | 0.934 | 0.993 |
| Luma errors > 20 levels | 2.177% | 1.309% |

There is a substantial cost under load. An early dual-sample capture measured 10.16 ms median and 13.57 ms p95. The later paired 432-frame run recorded 19.99 ms median and 36.83 ms p95 against 7.93 and 26.21 ms for the earlier renderer, including GPU scheduling gaps. The fixed pair missed 16.67 ms on 232 frames. A depth prepass saved geometry time but introduced depth tie differences. I left it out. These are native GPU spans and exclude browser presentation. In the archived timing JSON, the candidate was passed as the alternate renderer, so it is named `baseline`. The previous build is named `current`.

At 960 × 540 the settled still view changed by 0.011 luma levels per frame on average. The bare wood under the bottle rose from 38.75 to 108.91 when it was removed, while adjacent wood rose from 97.57 to 99.50. All ten Node tests, the production build, aim, shot, reload and bottle checks passed. Replaying the dense still target after integration produced the same SHA-256 digest. Data is under `results/quality/coverage`. Raw captures and transient checkpoints stay in `.research/range-quality`.

## 2026-12-26 — Patch density and switchable light response

The earlier renderer interpolated lighting between the original mesh vertices. One floor quad spans 2.5 m, and a long transverse beam is 9.1 m across. Direct light near a fixture can vanish when all corners are much farther away. The new patch grid refines flat static quads with matching normals and affine UVs. It leaves the authored gun, prop triangles, collision meshes, and BVH unchanged. It adds 22,937 lighting vertices and 31,820 raster triangles. Secondary rays still interpolate the original BVH corners, so reflection lighting remains coarser than the primary surface lighting.

An independent lamp test compares fully on, fully off, on-to-off and off-to-on sequences. All four use the same frame number, frozen camera, geometry phase and pseudorandom ray sequence. Four camera positions isolate the two paper lanterns, the central illuminated target and the T lamp. The test excludes the fixture's projected bounding box and a five-pixel margin. For the affected set, it takes nearby pixels whose on/off luma differs by at least eight levels. For the control it takes distant pixels with less than half a level of on/off difference. Pixel membership is recomputed within each variant. The measurements average eight events equally. Each uses 100 warmup frames, 768 × 432 output and a 60 Hz timeline.

| Strategy | First-frame residual | After 60 frames | After 180 frames | First-frame control MAE |
| --- | ---: | ---: | ---: | ---: |
| Combined irradiance cache | 98.5% | 68.7% | 27.3% | 0.038 |
| Separate lamp energy, reset whole region | 31.0% | 7.0% | 2.4% | 1.678 |
| Reset only relit triangles | 31.3% | 7.1% | 2.4% | 0.029 |
| Preserve ray history separately | 20.7% | 6.8% | 2.5% | 0.023 |
| Also suppress duplicate direct emitter hits | 18.3% | 4.6% | 1.5% | 0.022 |

Residual is absolute luma error against the new settled state, divided by the contemporaneous on/off difference on the affected set. Values under `results/quality/lamps` use a fixed preliminary calibration for every variant. The test measures response to a light change and cannot establish absolute radiometric accuracy.

The observation cache now stores direct lamp energy separately from the low-pass indirect estimate. Two half-precision values share the old validity word. A zero word indicates missing data. On a lamp change the compute pass recomputes direct energy in the fixture's reach while keeping the other observations. A tag on the solved illumination tells the display filter which surfaces need new color. Using a false motion vector here discarded valid shadow history, especially under the T lamp. A separate material tag fixed this. The explicit lamp sample also made a second diffuse sample of the same emitted light redundant. The camera's glossy rays still see the luminous material.

During the lighting search a repeated 84-frame run at 1280 × 720 differed in one green value by one level. Seeding new observations with an explicit assignment instead of mixing stale values at weight one removed the discrepancy on three consecutive restarts. Deliberate lamp tests, a shadow probe and independent dense integration used the new material encoding, which carries roughness and the fraction of illumination due to the key strip.

## 2026-12-26 — Calibrating the range lighting

I used the supplied image to set a visual target for the entrance. The native calibration worker renders the full scene for each candidate. The fit uses regional RGB and chroma, luma quantiles, contrast across 25 regions, and a coarse 32 × 18 image with the HUD area excluded. A robust penalty reduces sensitivity to target and weapon positions. The fit uses 62% regional statistics and 38% spatial error. A regularization term discourages extreme coefficients. No reference pixels or screen masks are present in the application.

| Search | Size | Frames per candidate | Generations × population | Seed | Best unregularized loss |
| --- | --- | ---: | ---: | ---: | ---: |
| A | 640 × 360 | 42 | 60 × 20 | 7731 | 3.365 |
| B | 1280 × 720 | 84 | 72 × 20 | 881 | 3.378 |

Search B started from A. Its renderer used the revised emitter and switch response, so the two losses do not give a controlled comparison. I deployed B as the initial calibration. It preserves bright practical lamps, adds finite volumes of illuminated air around ceiling banks, and relates directional gloss to the cached irradiance. The reference is one particular artistic treatment of the range. Fitting that view cannot demonstrate physically accurate transport or generalization.

The near bottle test measured 37.46 luma levels on the shadowed wood and 97.49 after removal, with 1.45 levels of change in the neighboring control. A 960 × 540 stationary test over 48 transitions after 80 warmup frames measured a mean absolute change of 0.00645 levels and no changes above five. Longer observations revealed slow fluctuations. The 600-frame entrance measurement after 128 warmup frames had a similar mean change of 0.00566, yet the RMS across pixelwise temporal standard deviations was 0.4704 and 1.82% of pixels spanned over five levels. Both metrics belong in stability testing.

Search settings, history, chosen values, three views and the short stability report are in `results/quality/lighting`. The native camera replay uses unscaled GPU color attachments. Browser UI, browser compositing and monitor refresh are outside these measurements.

## 2026-12-26 — Learning the final image and re-estimating reflections

Two separate networks act after the NePT surface prediction. The reflection network estimates HDR incident light before the material response. The display network sees two fixed shaded subpixels, their luminance disagreement, four neighbors, motion, material flags, and reprojected color and history age. Its two sigmoid outputs control spatial reconstruction and feedback in motion. At rest, feedback is explicitly limited to 0.978 and the running estimate's available sample count. The output of one step enters the next training step through the differentiable bilinear warp.

I trained ten recurrent display variants for 16,000 optimizer steps apiece. The early training data used 24 paths, 48 frames per path at 768 × 432, with one independent dense reference per frame. These clips predate the new range light calibration. Each variant ran against eight development paths. The simplest reprojection with bilinear filtering scored 6.028 RGB RMSE and 3.827 temporal error. A larger 32/16 hidden network with five-tap reprojection scored 6.028 and 3.866. I chose bilinear and 16/8 hidden units for transfer to the new lighting. The model has 362 weights and biases. Its twelve inputs and two outputs are separate from the lighting cache's model. Results including a second seed, temporal weighting, edge weighting, unroll length and width are under `results/quality/resolve-study`.

The prior four-way reflection estimator had two identical candidates in 1,974,359 inspected records. The immediate and local colors coincide on this ray lattice. I kept an ablation using the same inputs, then tried an inverse-luminance average as an additional color estimate, with material roughness in an unused channel. The dataset has 116,686,098 linked training observations with 192 independently integrated reflection rays per target. The development set has 26,568,976 observations with 256 rays per target. Training unrolls the candidate's own predictions. The controlled model comparison evaluates 24-step tracks. Its HDR RMSE is 0.06961 for the prior checkpoint and 0.04721 for the 16/8 hidden model named `balanced`. The chosen checkpoint came from step 19,200 of a 24,000-step run. It has 380 parameters. The shared model bundle remains intact.

I then replayed the eight complete development paths with updated lighting and independent per-subpixel integration. These captures still use the prior schedule for surface lighting, which isolates reconstruction. All RGB and derivative errors below are in levels on a 0–255 display scale. The detail ratio measures mean absolute horizontal luma differences relative to the reference.

| Variant | RGB | Temporal | Edge | Detail ratio | Lower third |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous reflection and display | 5.285 | 3.486 | 16.429 | 0.969 | 4.624 |
| Retrained reflections with the same inputs | 5.199 | 3.454 | 16.414 | 0.967 | 4.410 |
| Learned display alone | 4.952 | 3.117 | 15.071 | 0.957 | 4.358 |
| Both of those changes | 4.860 | 3.094 | 15.063 | 0.954 | 4.138 |
| Both with the extra reflection estimate | 4.859 | 3.092 | 15.064 | 0.954 | 4.133 |

Whole-image gains from the extra estimate were tiny, even though the isolated reflection gain was measurable. Most of the visible improvement in these trials came from the final reconstruction. For reproducibility, the model fixture exporter evaluates FP32 on CPU before the WGSL parity check. Tests also check the actual deployed weight counts, activation functions and all 16 fixture rows.

## 2026-12-26 — Stable light transport for stationary and moving surfaces

A 600-frame still test localized the slower variations to light strips, wood highlights and floor reflections. I changed the ceiling emitter sampling to a pair of stratified taps, one on each half of the strip. Their shift follows a base-two radical inverse. Hemisphere samples advance by a separate low-discrepancy sequence at each surface visit. Repeating a single seed forever suppressed motion but gave a poor lighting estimate. The deployed solver keeps sampling and splits slowly converging stochastic light from rapidly changing direct illumination. Each vertex stores its last position, effective visit count and direct contribution along with its original irradiance, slope and light powers.

The active scene has 114,975 surface vertices after excluding 7,914 unused export slots. The schedule stores a permutation in the spare fourth normal component of the solver's private mesh copy. After four full updates it visits the weapon every four frames, moving-target groups every three and the other vertices every twelve. Dense visits on a switch retain the same phases. A faster three/two/twelve schedule reduced computed weapon error further, with similar image RMSE. The four/three/twelve version uses fewer rays.

For a stationary view, the native solver probe replaces sparse work with independent sampling of every active vertex at every step. It starts averaging at step 24. This gives a high-sample estimate of the same NePT lighting equations. It shares the scene, approximation to secondary hits, emission model, path clamp, BRDF and material maps. Absolute physical accuracy remains unmeasured. Comparison against a 4,096-step solve gave the following unweighted RGB irradiance errors.

| Strategy | Frame 4 | Frame 48 | Frame 128 | Frame 600 |
| --- | ---: | ---: | ---: | ---: |
| Earlier cache | 0.05566 | 0.04238 | 0.03017 | 0.02277 |
| Stratified emitter pair with progressive accumulation | 0.02604 | 0.01641 | 0.01061 | 0.00465 |
| Split direct energy, four/three/twelve schedule, neutral startup | 0.02352 | 0.01489 | 0.00989 | 0.00448 |

The animated test independently solves each sampled pose for 192 dense steps. A sequence has 129 lead-in frames followed by 96 simulated frames. I saved 25 points at steps 1, 5, 9 and so on through 93, plus 96. The weapon log-irradiance error during reload improved from 0.24569 to 0.05651, and during the walk from 0.17254 to 0.06839. Log error uses a 0.12 offset. The snapshot reference also drives the full native renderer at three times each dimension and 64 rays per relevant subpixel. The measurements average walking, reload, aim and carousel equally at 960 × 540. Temporal error here uses successive saved samples rather than adjacent 60 Hz frames.

| End-to-end development test | RGB | Temporal | Edge | Detail ratio | Lower third | Luma errors above 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier calibrated lighting | 4.965 | 4.655 | 16.096 | 0.950 | 4.554 | 1.129% |
| New solver, sampling and learned filters | 4.255 | 3.896 | 14.813 | 0.952 | 3.512 | 0.809% |
| Also restore low-contrast texture detail | 4.278 | 3.918 | 14.762 | 0.996 | 3.529 | 0.815% |

I chose the last row. Adjusting contrast only where nearby colors are close and the two subpixels agree helped preserve texture without sharpening wire silhouettes. It added 0.023 RGB RMSE. The full model passed the native shadow check with the bottle area brightening from 37.36 to 96.83 while the control moved 0.91 levels. GPU fixture errors were below 0.0000005 for all four networks. The 36-frame entrance replay matched the pre-integration capture byte for byte.

The screen rays use a 31-step lattice with two coordinates for strip visibility and three for reflections. The cycle is coprime with the four pixel phases. A separate 13-step version showed slightly less variation and slightly higher persistent image error. Extending display history to 96, 150 or 220 frames reduced some single-frame changes but increased persistent errors after convergence. I retained the 48-frame cap. The projected extent used when a prop disappears now accounts for the contact taps as well as the strip shadow. The original switch test did not cover ordinary objects. The extended test covers two bottles, a can and a cylinder, in both directions. A fifth proposed view of the vase had too few qualifying visible receiver pixels outside its projected bounds and was excluded.

Artifacts are under `results/quality/transport`. The `irr` reports hold per-vertex results, `measurements` holds image comparisons, `drift` contains per-frame stability, `contacts` contains the causal removal tests and `settled` compares stationary images against 2,048-step lighting with 144 rays per qualifying subpixel and 3 × 3 coverage. In stationary reports, late bias is the RMS of the four-frame mean RGB residual, and drift is the RMS of the pixelwise luma standard deviation at frames 600, 660, 720 and 780. The development labels `ml0`, `blend1` and `screen1` correspond to the prior surface solver, the new solver without contrast restoration, and the integrated image respectively.

## 2026-12-26 · Live tour, cloth and lighting controls

The range integrates Jolt for rigid objects and the released [NeDO model](https://arxiv.org/abs/2612.31513v2) for seven banners. The 60-second script visits the lane, aims, shoots 29 times, reloads, and hits the blue cloth twice. A fixed-seed run made 29 contacts with the requested targets. The GPU cloth solver updates visible geometry and ray triangles. Two learned iterations and five corrective sweeps run at a 60 Hz simulation step. These settings are specific to the game.

The twelve overhead circuits fail in a randomized order. A bitmask keeps them off until reset. The same switches control visible tubes, shadows, the diffuse solve and haze. Local lamps, muzzle flashes and the weapon light remain. The lamp uses a 320 × 320 visibility map traced from the animated weapon and affects primary and reflected hits. Secondary diffuse scattering of the beam remains omitted.

[Outage measurements](results/quality/tour/flashlight-outages.json) freeze twelve cut poses at 768 × 432 and use 192 frames per phase. The last 60 frames measure noise. The mean response on affected pixels reached 95.5% on the first frame and 98.8% by frame 64. Mean luma changed from 20.22 to 17.62 and temporal standard deviation from 0.056 to 0.063 levels RMS. Mean visibility RMSE moved from 0.0351 to 0.0369. Earlier [measurements without the beam](results/quality/tour/initial-outages.json) use different conditions.

The previous bottle test used an absolute 30-level threshold tied to earlier light powers. Against the current fixtures, the shadowed wood changed from 40.95 to 64.37 after eight frames and settled to 64.35 by frame 192. The new check requires at least 15 levels of signal, at least 90% recovery and control drift within 15% of the signal. Measured drift was 0.30 levels.

## 2026-12-26 · Four-network ablation

[Seven controls](results/quality/tour/ablation.json) compare 100 matched views on walk, rack, near and slider using an independent dense solve at every sampled pose. RGB RMSE was 4.155 with fixed weights, 3.587 with the earlier motion-aware temporal filter and 3.567 with all four networks. Fixed display coefficients alone raised error to 4.155. Holding cached light increased error to 3.584. Replacing only the shadow network with the hand-written rule reduced RGB error to 3.539 while increasing edge error from 11.073 to 11.088. These are development and stress clips. The reference shares the transport model.

Two paired full tours at 1080p alternated one-second blocks with recorded transforms and cloth impulses. Discarding the first block yielded [65.97 learned vs 67.98 fixed FPS](results/quality/tour/paired-fixed.json) and [21.98 learned vs 23.35 hand-written FPS](results/quality/tour/paired-analytic.json). The variation across runs is much larger than the within-pair differences. These synchronized rendering rates exclude Jolt and browser presentation. The [first instrumented tour](results/quality/tour/initial-gpu.json) also showed long gaps between passes. There is no isolated network throughput win here.

The combined repository keeps the archived Python and CUDA sources, trained checkpoints, WebGPU lab and range, and a GoWebFrameWerks/Widgets publication together. Large captures stay under ignored `.research/`. For reproducibility see [the experiment guide](tools/quality/README.md).

## 2026-12-26 · Surface links and moving light in Range 20

The old display mesh had more lighting samples than the triangles used by a reflected ray. A hit in the middle of a wall could inherit the shadows at its corners. Both now use the same subdivision of flat, affine quads. Spacing depends on dimensions, independent of texture and location. Every overhead strip shares a symmetric angular distribution. The four new prints have no emission.

Each eligible vertex now keeps a rotating set of up to 24 cosine-weighted hits. A link stores one vertex sampled according to the hit's barycentric weights, plus the paint sampled at the actual hit. The exchange pass reads current shadowed direct light and previous indirect light. A circuit change discards old indirect energy and schedules two more exchanges. Sampling is approximate. Visibility can lag on moving objects, bright paths are bounded, and the cache uses about 32 MiB for links on this mesh.

The flashlight, muzzle, fire and sparks need an immediate response. Each active source sends 128 rays into the same scene hierarchy. The first hit supplies the reflected flux. Each receiver tests a subset, chooses a return path weighted by luminance, and checks its visibility against geometry. The result stays out of the slow cache. This adds one diffuse reflection. The emitter sampling, limited reach and finite sample footprint trade accuracy for stable interactive cost.

I compared the rolling irradiance average with cached links at four fixed poses using the native WebGPU renderer, 448 × 252, 96 frames per steady state. With all 12 circuits cut simultaneously, the rear view's first frame differed from its own final 14-frame mean by 13.38 display levels RMS before and 0.58 after. The firing line changed from 4.23 to 1.18. This measures settling speed against each method's own output. It does not establish physical accuracy. Reproduce the current side with `node tools/quality/response.mjs blackout src/range/renderer.js 448 96`. The earlier ablations and throughput figures above predate these changes.

The live demo targets 30 Hz with a 180° shutter. It includes sight focus, exposure control, HDR effects, surface relief and attached impact marks. Projectiles lose energy to drag and contacts. Chain sections follow the suspended discs. NeDO fabric and Jolt objects react as a blast front reaches them. All 22 effect clips match the NEON-3D source bank. See [game controls](GAMEPLAY.md), [capture instructions](tools/quality/README.md) and [asset terms](../THIRD_PARTY.md).

## 2026-12-26 — Optional full display speed

Use U to remove the 30 Hz presentation cap or start with `?range&fps=max`.
The tour consumes elapsed time and subdivides long frames for physics.
The 180° shutter spans half of the measured interval at full speed.
The default 30 Hz mode still uses a fixed 1/60 s exposure.

The [native 1080p tour](results/quality/tour/max-1080.json) submitted 3,601
frames in 43.52 seconds, including the 60-second wrap at the end. The
simulation ran at 60 steps per simulated second. All 29 shots hit their
targets, including two hits on cloth. The median GPU time was 8.26 ms
and the 95th percentile was 16.91 ms. About 5.2% of the measured frames
missed 16.67 ms. This is an offline WebGPU throughput measurement.
It excludes browser display and HUD work. Reproduce with TOUR_MAX=1,
TOUR_PROFILE=1 and `node tools/quality/tour.mjs max-1080 60 1920`.

# Range image experiments

Run these commands inside the `demo/` directory with Node.js 26, native Dawn via `webgpu@0.6.2`, and Python with NumPy and Pillow. Neural training also uses CUDA PyTorch. On Windows, set `$env:PYTHON` to the interpreter for native image decoding. It checks the project and research virtual environments, an existing sibling NePT environment and then `python` on PATH. Run the Python scripts with the same interpreter.

Raw clips, checkpoints, progress logs and native probes are local to `.research/range-quality`. They can take tens of gigabytes. Use a fresh tag when changing a renderer or capture configuration. The browser loads only the application source and its selected models. No reference image or clip is required for gameplay.

## Basic comparisons

```powershell
node tools/range-proof.mjs home bench cleared shot aim reload walk
node tools/quality/views.mjs gallery src/range/renderer.js still,near,carousel,reverse 1920 128
node tools/quality/flicker.mjs stationary src/range/renderer.js still,near,rack,steel,lights 960 600
node tools/quality/lamps.mjs response src/range/renderer.js - 11,7,14,16,4,18,28,46 768 180
```

Use `$env:LAMP_WARMUP='240'` to reproduce the longer removal study. The original fixture test used 100 frames. The on/off pairs share pose, clock and ray phases. The fixture or prop's projected bounds plus a small margin are excluded. Percent residual is the remaining luma discrepancy divided by the current on/off signal on nearby affected surfaces. Off-screen or near-empty regions fail the test.

## Current range with and without inference

Run each command separately from `demo/`. Each pair gets the same 3,600-frame physics and camera replay at 1920 × 1080. Use a fresh tag and set both `PAIR_REVERSE=1` and `PAIR_CREATE_TRIAL_FIRST=1` for the second pass. The default presentation cap does not apply to this native replay.

```sh
node --expose-gc tools/quality/paired.mjs fixed-a 1920 60 range-fixed
node --expose-gc tools/quality/paired.mjs analytic-a 1920 60 range-analytic
node tools/quality/paired-summary.mjs fixed-a analytic-a
```

Both alternatives replace all four rendering networks and skip both learned cloth steps. The banners still integrate forces, respond to impacts and run five red-black relaxation sweeps. The fixed version keeps the display filter structure and uses constant coefficients. The analytic version uses the separate hand-written temporal filter. Both retain the current traversal, moving shadow repair, two coverage samples, unlocked shutter, effects and ray schedule. Each renderer gets its own histories and cloth state. Shader compilation, checkpoint checks at setup, Jolt simulation and browser presentation are outside the timing. Use `range-repeat` for a pair of identical neural renderers. The older `fixed` and `analytic` commands below use the earlier traversal and keep learned cloth active.

Set `PAIR_VERIFY=1` on a separate `range-analytic` or `range-fixed` comparison for final RGB differences, including every switch and muzzle flash. The [screen-space cluster study](../../../research/RAY_CLUSTERS.md) explains the separate `range-half` cost test and offline training commands.

## Does a moving prop leave a shadow trail?

Run `node tools/quality/shadow-trail.mjs TAG 640 8` from the demo folder with a new tag. The script saves `trail.json` and matching reference, original and candidate crops under `.research/range-quality/TAG/`. Frames 0, 12, 24, 32 and 40 show the start, midpoint, end, eight frames later and sixteen frames later. A nonzero exit after saving the crops means at least one arm missed the quality threshold.

The removal test exercises a visibility toggle. A sliding bottle stays visible the whole time, and the wood under its shadow has zero screen velocity. Test those pixels independently. Keep the camera fixed and move one rigid prop for 24 frames at 60 Hz. Hold the new pose for another 16 frames. Use a second bottle and a can to check transfer. Use the same ray phases and 96 warmup frames for every arm.

Compare display luminance before motion blur against an 8 × 8 integration of the ceiling strip at each visible bench pixel, with display history disabled on the reference. This reference isolates the shadow and temporal filters. The rest of the lighting model is shared. Exclude foreground pixels and their immediate neighbors. Report newly lit and newly darkened wood separately where dense shadow attenuation changes by at least 0.08 in the last eight frames. Measure flicker on wood that stays lit or shaded throughout. Also measure the error eight and sixteen frames after the slide stops over the union of previously affected wood.

The earlier candidate (set `SHADOW_FEEDBACK=candidate`) limits display feedback only when a stationary shadow receiver's history lies outside the current five-pixel luminance range. Require a reduction of at least 25% in moving RMS error on each bottle, no increase on the can, no increase in eight-frame residual on any prop, and no more than 0.1 added RMS display levels of frame-to-frame variation on stable wood. Reject missing coverage. Use the original 15-level bottle removal check as a separate requirement. Set `SHADOW_FEEDBACK=swept` to refresh every overlapping region with the same eight rays. The default crossing test checks both poses of the moving blocker at the same eight strip positions. When the count changes, it traces the whole scene for those positions and rejects stale display history. The test validates all four corners of each prop on the table throughout the slide.

If the local test passes, check the five stationary views with `SHADOW_FEEDBACK=baseline` then `SHADOW_FEEDBACK=crossing` using the flicker command below with a new tag for each. For matched cost, run `node tools/quality/paired.mjs TAG 1920 60 shadow-cross` and repeat in reverse order. Use `shadow-repeat` for the unchanged pair. Both arms use directional gather sorting and early ceiling shadow termination. Use `PAIR_STATIC=1` to hold the view during the same replay. The summary includes reconstruction, temporal and total GPU time. The earlier feedback heuristic remains available as `shadow-trail`.

## Does flashlight bounce reach the sights?

Run `node tools/quality/weapon-return.mjs sight-v2` with a fresh tag. Replay the seed-23 tour at 30 Hz with physics and cloth. Freeze six poses after the last circuit goes dark. First render a discarded stationary block so the first measurement does not immediately follow motion. For each comparison reset the lighting history and suppress flashes and particles. Use 23 identical warmup frames followed by a single measurement at 960 × 540. Only the weapon's return calculation changes. At 56.9 seconds switch the beam off twice after priming the cache with different light and require identical incident light and display values.

| Arm | What changes on the gun |
| --- | --- |
| live | Standard 16 candidates, one visibility ray, 5 m cutoff |
| none | Remove the beam's indirect contribution |
| reach | Remove the distance fade and cutoff |
| reach32 | Average two disjoint groups of 16 without the cutoff |
| dense | Check each eligible first hit out of 128 for visibility, without the cutoff |
| dense5 | Same exhaustive sum with the standard fade and cutoff |

The dense reference reuses the same 128 emitted rays, geometry, material approximation and vertex smoothing. It isolates the connection estimator. It cannot measure missing higher bounces or error from the choice of emitted rays. Compare dense5 against dense to separate distance bias from sampling noise.

The report measures linear incident RGB RMS error and pre-temporal display RMS error in 8-bit units. The position and incident buffers use the first coverage sample. The displayed image combines both samples. The sights crop includes gun pixels in the central 15% of image width between 38% and 65% of image height when zoom exceeds 0.9. It can include the slide. Every comparison requires identical first-sample geometry and unchanged incident light off the weapon.

Before trying a runtime change, require at least one display level of RMS error in the sights crop on average and a candidate that cuts mean error there by at least a quarter without increasing mean whole-gun error. Weight each pose equally. A passing candidate still needs a moving comparison for flicker and frame cost. Leave the renderer alone if there is too little signal to explain the dark sights.

## Does a burning cylinder light its surroundings?

Run `node tools/quality/fuel-light.mjs` from `demo/`. It fires at the cylinder on the front bench, freezes the pose before detonation and looks down from the side. The ceiling circuits and flashlight are off. The pilot flame is visible in every image. The comparison removes sparks, the muzzle pulse and debris so that they cannot supply a second source.

The script writes four 960 × 540 images and a metrics file to `.research/range-quality/fuel-light/`. Compare `baseline.png` with `bounce.png` to see the added lighting. The direct-only pair is `unlit.png` and `direct.png`. Subtract the direct-only change from the full change to isolate the indirect contribution. Measurements use linear HDR values before bloom, grading or display history.

Count warm direct responses and additional red bounce within 1.2 m, excluding the gun and the cylinder. Check for direct changes outside the source radius plus a 1 cm tolerance. A separate Three.js ray test checks the cylinder shadow. Five rays must all intersect the tank before the receiver to qualify as a shadow interior. This excludes the deliberately filtered boundary. The diagnostic checks response and containment in this view. It does not calibrate flame power against a physical reference.

## Do particles borrow light from the wall behind them?

From `demo/`, run `node tools/quality/smoke-light.mjs --strict`. The probe uses the production particle vertex shader with fixed positions, synthetic visibility and a controlled pulse depth map. It checks muzzle smoke, a chip, a brass case and a grenade. Changing a red background to blue must have no effect on their linear RGB before blending. A visible tube or a nearby flash must change it. Occluding both must give black.

The two rotating bodies are viewed end-on. Their covered areas must match a projected disk within 6%. Moving the flash from left to right must move the center of the reflected red light by at least one pixel to either side of the center. The test does not measure indirect light or the cost of ray traversal.

## Does moving smoke leave a trail?

From `demo/`, run `node tools/quality/particle-history.mjs --baseline` to measure the original display filter. Use `--analytic` to select the hand-written filter. The paired test uses `--strict` in place of `--baseline` once the coverage change is present.

The native probe holds the camera and geometry still for 56 frames, adds a single drifting puff for 12 frames, then removes it for eight. The same sequence runs without the puff to subtract the background at each ray phase. There is no flash to trigger the existing history reset. The test reads two textures, one just before temporal filtering and one just after. Both are in display space before motion blur.

For each pixel, subtract the smoke-free replay from the smoky replay. Compare that difference before and after filtering. Score pixels where the current effect exceeds four levels of RGB RMS on a 0–255 scale. On removal, measure residual smoke over the union of those pixels. Check the outer fifth on each side for unrelated changes. The strict comparison requires at least a 75% reduction in first-frame error, error across all active frames and residual on the first clear frame. The maximum change in the side regions must stay below 0.1 levels. This is a temporal response test. The current image is a measure of the input signal, not a physical reference for the appearance of smoke.

## Screen reconstruction

```powershell
node tools/quality/capture.mjs dense-dev dev 768 36 3 6
node tools/quality/capture.mjs trial-dev dev 768 36 1 0
python tools/quality/score.py trial-dev dense-dev --snapshot 18
```

The final numeric arguments give scale per axis and ray grid width. The dense example shades nine subpixels with 36 rays for each applicable lobe. A zero grid selects live sparse reconstruction. The optional last argument selects a compatible renderer module. The score reports display RGB RMSE, the luma residual's temporal derivative, edge error, horizontal contrast relative to the dense image, lower-third error and outlier rate. An optional snapshot shows candidate, reference and a fourfold amplified absolute difference. Use `gpu_score.py` for larger captures. Check the available GPU memory first.

`paths.mjs` defines the train, dev, holdout and stress splits. You can also pass a comma-separated list. Each ordinary replay starts with 48 warmup frames. Keep capture settings, surface solver and source assets the same between variants when isolating reconstruction. These dense images share the lighting model. Different internal resolutions also affect texture filtering, contact shading and bloom.

## Independent surface integration

```powershell
node tools/quality/transport-probe.mjs dense-field src/range/renderer.js dense 4096 still 572903
node tools/quality/transport-probe.mjs sparse-field src/range/renderer.js candidate 1200 still
python tools/quality/transport-score.py dense-field sparse-field
```

This native-only probe skips rasterization and reads the solved irradiance directly. Each dense step traces six fresh cosine-weighted rays per active vertex. It interpolates all three hit endpoints, keeps the same per-endpoint radiance clamp, and averages indirect lighting after 24 transient updates. The salt selects the independent random stream. The dense path shares the renderer's geometry, material sampling, fixture model and spatial filtering. It measures how well the sparse method tracks this particular transport equation. It cannot validate the absolute photometry of that equation.

By default the probe and screen replay use the original benchmark mesh. Set `TRANSPORT_SCENE=range` for the interactive scene with printed panels and articulated chains. Set `TRANSPORT_OFF` to a 12-bit mask of disabled strips for both captures. A value of 4095 leaves the practical lamps on. Keep the settings identical for replay. Geometry fingerprints prevent comparing different vertex layouts. The reference is intended for stable poses, without muzzle flashes, transient explosions or changing cloth between samples.

### Can fixture responses be added?

Use one pose, one seed and four lighting configurations. Use the same seed in the four runs so that the sampled ray directions agree. Two complementary masks split the twelve overhead fixtures into left and right banks. Subtract the lamps-only response once to avoid double-counting it.

```powershell
$env:TRANSPORT_SCENE = 'range'
$env:TRANSPORT_FIELD = 'indirect'
foreach ($mask in 0,4095,1365,2730) {
  $env:TRANSPORT_OFF = "$mask"
  node tools/quality/transport-probe.mjs "banks-$mask" src/range/renderer.js dense 128 still 572903
  if ($LASTEXITCODE) { throw 'Lighting capture failed' }
}
python tools/quality/transport_closure.py banks-0 banks-4095 banks-1365 banks-2730
Remove-Item Env:TRANSPORT_OFF, Env:TRANSPORT_SCENE, Env:TRANSPORT_FIELD
```

The default field, `camera`, is the filtered cache the renderer uses before resolving screen shadows. For stationary dense runs, `outgoing` reads the unfiltered incident light that reaches secondary rays before multiplying by albedo and clamping. `indirect` isolates just the bounced component. Set `TRANSPORT_PRIMARY=fixed` for a control where the nearest fixture keeps its special sampling rules even after it loses power. All other fixtures retain their original sampling rules. This changes the lighting model for partial outages. With `fixed-material`, the same rule applies and a dark strip stays non-reflecting. The `linear` control also removes the clamps on summed direct irradiance and reflected endpoint radiance. Only the default camera field with live primary selection can be replayed. See the [fixture study](../../../research/transport_controls/range-closure.md) for measurements.

The report weights incident RGB by surface area, splitting each triangle equally between its vertices. It excludes the weapon and reports shell and prop errors separately. Negative predictions remain visible in the statistics. A mismatch can arise from changing the primary fixture, changing whether a surface emits, or clipping bright returns. Repeat with a different seed and more steps to check sensitivity to sampling. This measures the error of adding lighting responses with geometry fixed. It does not measure a frame rate.

For a motion comparison, generate the independent lighting for each captured pose first. This example makes 25 snapshots over 96 simulation steps. The first 129 simulation frames are the lead-in. The runtime replay still renders every intervening frame.

```powershell
node tools/quality/transport-probe.mjs irr-walk-truth src/range/renderer.js dense-motion 96 walk 89371
node tools/quality/transport-probe.mjs irr-walk-trial src/range/renderer.js motion 96 walk
python tools/quality/transport-score.py irr-walk-truth irr-walk-trial
$env:TRANSPORT_CLIPS='1'
node tools/quality/capture.mjs dense-walk walk 960 25 3 8 src/range/renderer.js
node tools/quality/capture.mjs trial-walk walk 960 25 1 0 src/range/renderer.js
python tools/quality/score.py trial-walk dense-walk
Remove-Item Env:TRANSPORT_CLIPS
```

The dense replay loads `irr-<path>-truth` and bypasses the ordinary gather and prediction dispatches. Use `TRANSPORT_STRIDE=1` at probe time and 96 frames for both captures to score every frame with `motion-score.py trial-walk --reference dense-walk`. Each extra pose needs a separate dense solve. Set `TRANSPORT_REPEATS` to change the default 192 iterations. The controlled sliding bottle and removal are native tests only.

For long stationary accuracy, create a `dense` field named `irr-<path>-stationary` for each frozen pose. Set `STATIC_CLIPS=1`, capture a single dense image and 16 sparse snapshots with otherwise matching dimensions, then run `python tools/quality/settled.py <trial> <truth>`. Clear the environment variable afterward.

## Neural experiments

`LEGACY_REFLECTIONS=1` selects the shared room model. `DISABLE_RESOLVE=1` selects the earlier handcrafted display filter. The native tools also accept explicit `REFLECTION_NET` and `RESOLVE_NET` paths for compatible checkpoints. Clear these variables between experiments. The reconstruction and training reports identify which lighting and sampling version supplied the data.

```powershell
node tools/quality/reflections.mjs refl-train train 768 48 192
node tools/quality/reflections.mjs refl-dev dev 768 36 256
python tools/quality/reflection_study.py --only balanced
```

For the original display study, generate training inputs with `training.mjs inputs train 768 48` and `training.mjs dev-inputs dev 768 36`. Generate matching dense captures named `training-ref` and `reference` with scale 3 and grid 6. Run `python tools/quality/study.py --only bilinear`. Running these steps with the current renderer generates fresh samples. The first display study used an earlier lighting calibration.

For the signed subpixel experiment, set `DIRECTIONAL_INPUTS=1`, generate `edges-train` and `edges-dev` with 36 frames each, and capture the dense targets `edges-train-ref` and `edges-dev-ref`. Clear the variable before running `python tools/quality/directional-study.py`. The study scripts reuse completed reports. Move the corresponding local reports and checkpoints to an archive before starting a new run with the same trial names.

## Reading the archive

- `results/quality/lighting` contains scene-wide coefficient calibration and native views.
- `results/quality/resolve-study` and `reflection-study` contain model settings and development results.
- `results/quality/transport` contains static, moving, causal and image measurements. The main animated comparison is `measurements/field-lit.json` against `measurements/field-screen1.json`. The `drift` folder contains five-view stationary runs under those same short names.
- `DEVLOG.md` lists the changes, choices, rejected trials and limitations. GPU timestamps exclude the browser compositor. Benchmark separately from training or other rendering work.

## Controlled network and lighting tests

Use different tags for each run. Set `PYTHON` to an interpreter with NumPy and Pillow. Close other GPU tasks when timing. The CPU and GPU clocks can vary during a run.

```powershell
python tools/quality/ablate.py my-ablation
node tools/quality/paired.mjs my-pair 1920 60 fixed
node tools/quality/paired.mjs my-second-pair 1920 60 analytic
node tools/quality/outages.mjs cuts src/range/renderer.js 768 192 all
python tools/quality/outage-score.py cuts
node --jitless tools/quality/cloth.mjs cloth-test 390 2 60 5
$env:TOUR_PROFILE='1'
node tools/quality/tour.mjs my-tour 60 1920
```

The ablation builds independent dense lighting for 25 poses on each of four paths. Reconstruction uses a double-resolution reference with a 4 × 4 sample grid. The sparse arms preserve the camera path and rays, changing only the neural or hand-written filters. The paired tour shares one Jolt trajectory, alternates 60-frame blocks between renderers and discards the first block. Compare times within each pair.

The outage test holds poses still and measures the switch and recovery against settled lighting. Restoration is only for measurement. The live tour restores power at reset. The cloth test uses `--jitless` to avoid an observed Node 26 ARM64 native crash. All data stays under `.research/` until explicitly copied to `results/`.

## Can the same rays run faster?

The native `paired.mjs` traversal modes use both learned renderers, identical NeDO cloth events and the same Jolt trajectory. They turn on the unlocked 180° shutter. Each 60-frame block replays twice with alternating order. The `learned` arm explicitly uses the original schedule and closest-blocker search. The combined `direction+first` arm uses the same mode as the updated game. Older neural comparisons keep their original traversal on both sides.

Traversal pairs share one WebGPU device and one read-only set of full-resolution material textures by default. Every mutable buffer, simulation and render target remains separate. Set `PAIR_SEPARATE=1` to use independent devices and textures. The report records this choice as `sharedAtlas`. Keep it consistent between runs.

| Control argument | Change |
| --- | --- |
| `repeat` | Same renderer twice to measure noise |
| `spatial` | Sort light queries by Morton order in the exported mesh |
| `direction` | Group nearby origins by dominant normal and the first ray's azimuth sector |
| `first` | Stop at the first opaque blocker when testing ceiling visibility |
| `direction+first`, `spatial+first` | Combine the specified ordering and early shadow exit |

Ordering runs once before buffer upload. Only vertices in the same schedule band and update phase may swap places. The original vertex IDs still determine the random sequences. Motion can reduce coherence over time. This needs a test across the entire path.

```powershell
$env:PAIR_VERIFY='1'
node tools/quality/paired.mjs traversal-pixels 640 60 direction+first
Remove-Item Env:PAIR_VERIFY
node tools/quality/paired.mjs traversal-a 1920 60 direction+first
$env:PAIR_REVERSE='1'
$env:PAIR_CREATE_TRIAL_FIRST='1'
node tools/quality/paired.mjs traversal-b 1920 60 direction+first
Remove-Item Env:PAIR_REVERSE
Remove-Item Env:PAIR_CREATE_TRIAL_FIRST
node tools/quality/paired-summary.mjs traversal-pixels traversal-a traversal-b
```

Use separate runs for equality and timing. Verification compares the actual RGBA bytes at offsets 0, 13, 26, 39, 52 and 59 in every block and on all circuit switches and visible muzzle flashes. Any byte difference fails. Never use readback runs for timing. Screen candidates on a shorter clip first. Before shipping, require matching sampled frames through the full tour and lower mean whole-frame GPU time in both orders at 1080p. Check the median and p95 for regressions, compare with the repeat control, and report startup sorting separately. Timer results exclude the browser and simulation. A faster gather alone cannot demonstrate higher FPS.

For pixel reports, the summary checks coverage against the recorded switches, flashes and regular sample times. It emits no timing data for those runs. For timing reports, it requires at least three seconds of data and checks corresponding frame times and light states before discarding block zero. Deltas are candidate minus original in milliseconds. A negative number means less GPU time. The balanced delta weights the two submission orders equally when the retained block count is odd. The rendering rate uses elapsed block time, including command submission and GPU waits.

`PAIR_CREATE_TRIAL_FIRST` reverses allocation order independently of `PAIR_REVERSE`, which reverses block submission. Run an unchanged pair in both orders to check for bias. The summary reports elapsed block time minus the sum of GPU spans in `outsideGpuMsPerBlock`. This can include host stalls, queue gaps and timer precision effects. It does not identify their cause. Keep those blocks in the FPS result.

## Diffuse transport and moving lights

Run from `demo/` with the same native dependencies as above.

```sh
node tools/quality/radiosity.mjs material-check all 768 76
node tools/quality/response.mjs blackout src/range/renderer.js 448 96
```

The first command captures identical poses with full color transfer, neutral secondary albedo and diffuse bounce disabled. The paint seen by the camera stays colored in every pass. Each JSON reports linear lighting differences on matching world surfaces, plus differences between the displayed images. The pigment map shows the linear full-minus-neutral difference scaled by 512 around gray 128. The diffuse map scales the linear full-minus-disabled difference by 360. Those visualizations exaggerate subtle changes. The full, neutral and direct PNGs are ordinary captures. Replace `all` with `booth,table,far,torch` for a shorter run.

The second command cuts all overheads together, switches the flashlight on and off, then restores the overheads. It records mean incident light, temporal noise and error relative to the last 14 frames of each phase. The poses and exposure are fixed. This measures the renderer's settling behavior. A converged independent path tracer would be needed for a physical error claim.

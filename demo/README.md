# NePT WebGPU

## Shoothouse release modes

[Full quality](https://monstercameron.github.io/nept/demo/?range&fps=max) uses four learned filters and two NeDO steps per cloth tick.
[Analytic](https://monstercameron.github.io/nept/demo/?range&fps=max&preset=analytic) uses the fastest configuration in the [paired native runs](../research/RANGE_FPS.md). Both retain full ray coverage, live color bounce, moving shadow checks, the 180° shutter, Jolt and reactive cloth. Analytic keeps five classical cloth sweeps and skips per-frame inference. Startup still validates model files. The HUD identifies the mode.

Both launch links remove the 30 Hz cap. The browser and display still limit presentation. Use **U** to switch pacing or [start at 30 Hz](https://monstercameron.github.io/nept/demo/?range). Append `&seed=23` for the recorded tour sequence. Browser frame timing can change the trajectory.

[Play Range 20](https://monstercameron.github.io/nept/demo/?range) · [Open the lab](https://monstercameron.github.io/nept/demo/?lab) · [Read the report](https://monstercameron.github.io/nept/research/)

Run `npm ci` and `npm run dev` from the [repository root](../). The local demo needs Node.js 24 or newer and a WebGPU browser. The browser renders on the GPU while the tour is open. Close its tab to stop rendering.

Run the direct Node and Python tool commands below from `demo/`. Paths in the [WebGPU log](DEVLOG.md) are relative to this directory. The [gameplay guide](GAMEPLAY.md) covers the controls and their differences from NEON-3D.

## Range 20

Open [the shoothouse](http://localhost:5177/?range) to watch the muted 60-second tour. Twelve overhead lights switch off one at a time until reset. Lamps, muzzle flashes and the rail flashlight remain independent. Enter the range for untimed play. Move with WASD, sprint with Shift, aim with right click and fire with left click. Drag to look if pointer lock is unavailable. R reloads, L toggles the flashlight, G throws a grenade, T pushes, X resets and Esc pauses. H toggles frame times, F toggles fullscreen and K or M mutes sound.

Press **I** to hold the tour at any angle. Press **B** to cycle between full diffuse color, neutral secondary reflectance and diffuse bounce off. The visible paint and direct lights stay in place. Watch the floor, the benches or a wall behind a prop. Press **L** to try the flashlight in the same pose. Press **U** or click **30 Hz cap** to switch between 30 FPS and the fastest rate the display and GPU can sustain. The [full-speed link](https://monstercameron.github.io/nept/demo/?range&fps=max) selects this mode at startup. Both modes use a 180° shutter. In full-speed mode the graph marks 16.7 ms as a 60 FPS reference. Adjust brightness with − and + or reset it with 0.

The range uses NePT exclusively. Rasterization records visible geometry and materials. WGSL traces the scene for lighting, shadow visibility and reflections. Four exported networks predict cached illumination changes, blend reflection samples, reconstruct shadows and combine spatial and temporal color. The range loads its own reflection and display checkpoints, leaving the lab models unchanged. The 95-parameter shadow network comes from pruning a 170-parameter checkpoint selected at 12,000 of 16,000 training steps. Extra shadow rays resolve small objects on floors and worktops. These shadows use one overhead fixture per sample and approximate the amount of light it contributes. The animated first-person weapon receives light but is excluded from secondary ray intersections.

Assets and their licenses are in `public/range`. To regenerate them from a sibling `neon-3d` checkout, run `python tools/range-export.py` with NumPy and Pillow installed. Generate the original printed panels separately with `python tools/range-panels.py`. The optional GPU check uses a recent Node.js with `registerHooks` (tested on 26.13), the included `webgpu@0.6.2` and a Python with Pillow. Set `PYTHON` to that interpreter to override automatic virtual environment selection. Run `node tools/range-proof.mjs bench cleared` to check the green bottle shadow before and after removal. The [revised ceiling distribution](../research/TRANSPORT.md#ceiling-strip-distribution) passed with 27.61 levels of contrast against a minimum of 15. The before, after and settled PNGs are saved under `.research/range-*.png`.

### Ray traversal

Compare the [ordered lighting queries](https://monstercameron.github.io/nept/demo/?range&fps=max&seed=23) with the [original order and closest-blocker search](https://monstercameron.github.io/nept/demo/?range&fps=max&seed=23&traversal=original). Run one tab at a time. The renderer reports the active mode in `window.range.traversal`. The same vertex IDs, update phases, ray counts and four networks are used in both modes. See the [paired results and limitations](../research/TRAVERSAL.md).

### Image stability

The shoothouse uses two fixed subpixel locations with independent depth and material samples. The resolve combines both with motion-compensated history. A separate 31-step sampling pattern integrates reflection and shadow rays over time. After four dense frames, the current cache schedule refreshes weapon vertices every four frames, moving targets every three and the remaining surfaces every twelve. Each patch stores up to 24 sampled surface links. A circuit change updates their illumination and drops the previous indirect history. The flashlight, muzzle, sparks and fire each get one additional diffuse bounce with its own visibility test. Moving targets and animated weapon parts use their previous transforms. The separate lab filter menu only affects lab scenes.

Run `node tools/range-stability.mjs current` with the native dependencies above to measure consecutive frame changes for a frozen scene, moving targets and a camera pan. An optional second argument selects a previous renderer.js for comparison. The script saves measurements to `.research/range-stability/current/summary.json`. Only the frozen scene isolates sampling changes. See `results/stability` for recorded results and full-size images.

For a longer test, run `node tools/quality/flicker.mjs still-check src/range/renderer.js still,near,rack,steel,lights 960 600`. Each view uses 128 warmup frames followed by 600 frames of real transport, ray and history updates. Each result includes the mean consecutive change, per-pixel standard deviation and total range. See [range experiments](tools/quality/README.md) for dense comparison, motion and retraining commands.

When a moving object casts a shadow on a stationary surface, the range compares the same eight strip positions against its old and new poses. A change in blocked count triggers fresh rays and a local display history reset. See the [moving shadow study](../research/SHADOW_HISTORY.md), [1080p tour with and without inference](../research/RANGE_FPS.md) and [screen-space tile experiment](../research/RAY_CLUSTERS.md). The tile experiment is offline.

### Training shadow reconstruction

Use the same native dependencies as the bottle check plus a CUDA-enabled PyTorch installation and NumPy. Run `python tools/run-shadow-study.py` from `demo/`. Training, validation, raw images and checkpoints are under `.research/shadow-data` and take several GB. The script leaves the deployed model unchanged.

The study captures the live WebGPU shader inputs and traces a denser reference with the same scene, lamp and ray-intersection code. It trains two frame-by-frame networks and a recurrent filter that backpropagates through twelve frames. Selection uses three validation paths with each model feeding back its own predictions. Five other paths compare shadow error, final RGB error and the delay after a bottle disappears. The reference changes shadow sampling alone. This measures reconstruction of the existing lighting approximation within one scene.

To evaluate a checkpoint independently, run `node tools/range-shadows.mjs bench <path-to-checkpoint> --invalidate`. With no checkpoint or flags the benchmark uses the original analytic filter. Each run reports synchronized CPU and GPU elapsed time including simulation, with readback and reference generation disabled.

### Profiling the range

Run `node tools/range-profile.mjs current 1920 42` followed by `node tools/summarize-profile.mjs current` using the native dependencies above. This requires timestamp queries. The interactive renderer can run without them. The profiler saves the timestamps and raw images under `.research/range-profile/current`. Pass the path to a second instrumented renderer.js as a fourth argument to alternate the two versions in four blocks. The optional profiler callback is the same for both versions. The results in `results/optimization` include the paired 1080p measurements, per-pass summaries and image comparisons.

After generating training sequences, `python tools/prune-shadow.py` writes a candidate to `.research/shadow-data/models/pruned.json`. It keeps units that activated on the training traces. The original checkpoint remains in `src/range/shadow.json`. The deployed checkpoint is `src/range/shadow-fast.json`. To check the deployed model against the original, run `node tools/range-shadows.mjs test src/range/shadow-fast.json --invalidate` and repeat with `src/range/shadow.json`. The scoring tool also needs the test and reference captures from the training study.

## Lab controls

- Use the top menu or arrows to change scenes. Drag to orbit, right-drag to pan, scroll to zoom and press R to reset. Space toggles object motion. Click the canvas first if a menu has focus.
- Cornell studio, Orbital bay, Sunlit loft and Turbine hall have a moving group. Stanford Dragon and Sponza have static geometry. The camera works in every scene.
- **View → Unlit** shows base colors with lighting and reflections disabled. **Beauty** restores the shaded image. **Normals** shows surface orientation. **Ray coverage** marks sampled reflective pixels orange and skipped ones blue.
- **Stabilization → TAA + denoise** is the default. **TAA** keeps temporal anti-aliasing alone. **Off** restores the original renderer output, including its own reflection reconstruction. Comparison views and the progressive reference bypass this extra filter. Pause motion to inspect steady lighting, then orbit to check edges and highlights.
- **Fit window** matches the viewport shape with a 1536-pixel width cap. Fixed sizes render at 16∶9 even if the preview is smaller. FPS measures submitted frames per second. GPU time samples the frame passes every eight frames if the adapter supports timestamps.

## Renderer choices

| Mode | What it does |
| --- | --- |
| NePT neural | Refreshes about 10% of vertices after four warmup frames. Uses the exported predictor on the rest and a second network to blend rough reflections. |
| Fixed blend | Uses the same sampling schedule with hand-set coefficients. Use this to isolate the effect of inference. |
| Full sampling | Updates every vertex and traces all reflective pixels. It still uses cached indirect light. |
| Screen-space | Marches through visible geometry for reflections with an environment fallback. Keeps the previous diffuse observation between refreshes. |
| Path reference | Pauses motion on entry. Traces one stochastic path per pixel per frame from the rasterized first hit, up to four bounces. Keep the camera still to accumulate. |

Full, half and quarter patterns apply to rough reflections. Mirrors and unsupported edges keep their samples. The 90% figure describes the diffuse cache schedule only. Primary visibility always uses rasterization. The path reference has a different shading model and is an approximate visual comparison.

## Implementation and assets

For a repeatable GPU stability check, run `node tools/stability.mjs 1920 0 still`. The arguments specify width, procedural scene index and motion (`still`, `moving` or `orbit`). Use scene 0 for Cornell or 1 for Orbital bay. The test uses the same shader pipelines with an offscreen render target. It prints results for Off, TAA and TAA + denoise in order. Frame differences include intentional animation in moving runs.

Append `--save` to the stability command to update the matching entry in `public/stability.json`. Reload [Render checks](http://localhost:5177/?checks) to see saved results alongside the current browser FPS and network parity.

Three.js manages the scene graph, loaders and orbiting camera. A native WebGPU pipeline consumes those meshes. See [the devlog](DEVLOG.md) for model checks, timings and limitations. All runtime assets are local. Python is only needed to regenerate the exports.

- [Stanford Dragon](https://graphics.stanford.edu/data/3Dscanrep/) comes from the Stanford Computer Graphics Laboratory. The decimated reconstruction and the source README are under `public/models/dragon_recon`.
- [Sponza](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza) comes from the Khronos glTF Sample Assets collection. © 2016 Crytek. See [asset credits](public/models/Sponza.md) and the [CRYENGINE limited license reference](public/models/LicenseRef-CRYENGINE-Agreement.txt). The local atlas contains 256×256 base colors generated with `tools/colors.py` and Pillow. Alpha masks, normal maps and original material parameters are omitted.
- The local meshes and textures are included for this experiment. Review upstream terms before sharing or deploying the project.
- `tools/export.py` reads the three local PyTorch checkpoints in [research/](../research/). The exported weights and fixtures are in `public/models/networks.json`.

# NePT research log

> **Repository edition.** The entries are unchanged from the original local log. Seven image and video links now point to an identical copy elsewhere in this folder. "Snapshot" and "archive" describe the full local archives. The published versions omit most intermediate images and unchanged sources. See [archived runs](runs/README.md) for what is included. Timings come from one computer and vary with load.

## 2026-12-25 · 001 · Can a small network accelerate diffuse light transport?

**Decision.** Keep the learned update as an experimental solver. Keep the uniform correction and its damped variant as the practical baselines. The network reduced error per iteration on fixed transport, but the current implementation took longer. Under noisy sampling, a three-line damping schedule beat the noise-trained model by step 16 in both test sets.

**Evidence.** [Frozen source and weights](runs/2026-12-25-001/) · [Run manifest and SHA-256 hashes](runs/2026-12-25-001/manifest.json) · [Primary summary](runs/2026-12-25-001/results/summary.csv) · [Independent evaluation](runs/2026-12-25-001/validation/summary.csv) · [Timings](runs/2026-12-25-001/results/timing.csv)

### Origin and hypothesis

[Neural Deformable Optimizer](https://zhoujingyu.com/nedo.pdf) by Jingyu Zhou and colleagues trains an iterative optimizer against the physical objective for an implicit simulation step. The transferable idea is to keep the governing equation explicit, use its error as supervision, and give the network repeated opportunities to improve an estimate.

In rendering, neural path guiding learns where to sample incoming light. A neural radiance representation stores or predicts the light field. Here the unknown is an ordinary array of patch radiances. The learned part chooses how to mix corrections to that array. Ray directions still follow the cosine law. No neural model stores the scene.

**Question 1.** At a fixed number of applications of the transport operator, can a learned correction reduce radiance error relative to classical iteration and a hand-derived approximation?

**Question 2.** If the transport estimate changes randomly each iteration, can the network retain that advantage?

**Question 3.** Do fewer iterations translate into less elapsed time on the local GPU?

This is a feasibility experiment with a discrete diffuse rendering equation. NeDO's mechanics objective does not transfer literally. Light transport is a fixed-point problem here, and a small sampled residual need not imply low radiance error. That is why evaluation uses a separate converged solution.

### Physical model and conventions

Each square patch stores one outgoing RGB radiance. Let F[i,j] be the probability that a cosine-weighted ray leaving patch i next hits patch j. Each row sums to one in a closed room. The diagonal reflectance operator R multiplies each patch and color channel by its albedo. E is emitted radiance.

    L = E + R F L
    X = L - E
    D = R F E
    X = D + R F X
    r(X) = D + R F X - X

X includes direct reflected light and all subsequent bounces. It excludes the visible emission itself, so an extremely bright lamp cannot dominate the error metric. D is computed once from the entire estimated matrix and shared by all methods. Start at X = 0. Each iteration computes a residual, chooses a change, adds it to X, and clamps the result to nonnegative radiance. For plain iteration, step one gives D. An accelerated step can approximate several bounces.

All albedos are below one. With row-stochastic F, the plain fixed-point map contracts in the maximum norm. This supplies a reliable reference for the discrete system. The same guarantee has not been established for the learned updates.

### Geometry, sampling and splits

- A closed unit cube has warm and cool side walls, a ceiling emitter, and one axis-aligned diffuse box resting on the floor. The camera cuts away the front wall for viewing only. The wall still transports light.
- The box has width and depth floor(n/3) and height floor(n/2) grid cells. Its position, emitter position and reflectances vary by seed. A patch beneath the box or on its underside is excluded.
- Rays start at uniform positions on each patch. Adding a uniformly sampled unit vector to the surface normal gives a cosine-weighted direction after normalization. Ray length is immaterial for the slab intersection. Count first hits, then normalize each row. Numerical edge misses are discarded subject to a guard in the [ray tracer](runs/2026-12-25-001/rooms.py).
- Even scene indices use a base reflectance drawn from 0.45–0.88. Odd indices use 0.89–0.96. Surface colors further scale those values. Lamp emission is (9, 8, 6.5).
- Each run uses one Monte Carlo estimate of F per room. **Fixed** uses that entire matrix for each update. **Sampled** draws 32 independent indices per patch per step from its row distribution, averages the incoming RGB values, and repeats with fresh draws. Methods share the same draws within each repeat. The first sampled update starts from zero, so those indirect samples have no effect.

| Split | Rooms | Grid | Patches per room | Rays per patch for F | Geometry seeds |
|---|---:|---:|---:|---:|---|
| Train | 32 | 6 × 6 per wall | 240 | 1,024 | 123–154 |
| Primary test | 16 | 9 × 9 per wall | 534 | 4,096 | 10123–10138 |
| Follow-up test | 16 | 9 × 9 per wall | 534 | 4,096 | 80707–80722 |

Material seeds equal geometry seeds plus 1,000. Different seeds can produce coincident box placements. Both tests are from the same family of rooms, at a higher resolution than training. The follow-up uses frozen weights and eight sampling repeats, compared with four in the primary run.

### Solver design

The [optimizer](runs/2026-12-25-001/solver.py) shares weights over all rooms and color channels. Each channel gets three global coefficients per step. The network cannot choose different coefficients for individual patches. Its spatial information comes from the residual field, the previous applied change, and a uniform approximation to the future bounces.

Let m denote the average over patches within one channel, r the residual and s the previous applied change. Assume every patch sees the same average incoming correction. The mean correction then solves m(delta) = m(r) + m(rho) m(delta). This motivates the extra term

    C = rho * m(r) / (1 - m(rho))

In a uniformly mixing room, r + C exactly solves the remaining linear correction. This is a strong prior, so the useful comparison is against the same prior without a network.

| Method in CSV | Change before clamping |
|---|---|
| bounce | r |
| uniform | r + C |
| anderson | Anderson depth 1, mixing the current and previous fixed-point images separately per channel |
| damped | (r + C) / max(1, k - 1), with zero-based k. Full steps for the first three updates, then 1/2, 1/3, … |
| nept | (1 + 0.65a) r + 0.65b s + (0.5 + 0.8c) C |
| noisy | (1 + 0.995a) r + 0.65b s + (0.5 + 0.8c) C |

The network has two 24-unit hidden layers, SiLU activations and a zero-initialized output layer. A tanh bounds a, b and c. The seven features are mean albedo, albedo spread, normalized current and previous mean residuals, normalized alignment of the current residual with the previous residual and with s, and the relative change in residual RMS. The sampled variant adds 1/(k+1) and permits smaller residual steps. Parameter counts are 867 and 891.

**Training.** Full batch Adam, learning rate 0.005, 250 updates, gradient norm clipped to 1. The fixed model unrolls six steps. The noise-trained model unrolls 16 with 32 sampled transitions per patch. Both minimize the mean over steps, rooms and channels of log(RMS(r) / RMS(D) + 0.00001), with a small floor inside RMS. Training uses the full estimated F to score each updated state even when the update used random samples. This needs a better training-time operator than the sampled update itself. Neither model receives reference images, solved radiances or teacher trajectories.

**Reference and metrics.** Iterate in float64 until the largest absolute change falls below 1e-11, checked every 20 steps, then convert to float32. A unit test compares this procedure with a direct linear solve. Report the arithmetic mean of per-room relative L2 error ||X - X*|| / ||X*|| over patches and RGB, averaged over repeats where applicable. Relative residual is ||r|| / ||D||. CSV values are fractions. Tables below show percentages. A relative error of 1% means 0.01 in the CSV.

### 001A · Fixed transport

The first exploratory run returned 0.444% mean error at step four for the learned model and 1.320% for uniform. The final run below retrained after factoring the uniform coefficient out of the loop. Small numerical changes can change training trajectories. Only the final checkpoints and tables are archived.

| Mean radiance error | Step 1 | Step 2 | Step 4 | Step 8 | Step 16 |
|---|---:|---:|---:|---:|---:|
| Bounce | 58.016% | 39.441% | 20.684% | 6.808% | 0.908% |
| Anderson(1) | 58.016% | 38.941% | 9.400% | 1.383% | 0.068% |
| Uniform | **15.982%** | 6.458% | 1.320% | 0.107% | 0.0023% |
| NePT | 18.364% | **4.510%** | **0.440%** | **0.009%** | **<0.0001%** |

Uniform had the best first step. NePT took the lead by step two. At four steps it beat uniform in 16/16 rooms, with about one-third the mean error. The mean for the darker half was 0.190% versus 0.629% for uniform. For the brighter half it was 0.689% versus 2.011%. NePT's worst room still had 1.520% error. Its mean relative residual was 0.546%.

[Raw measurements](runs/2026-12-25-001/results/metrics.csv) · [Four-step bounce](runs/2026-12-25-001/results/bounce_4.png) · [Four-step uniform](runs/2026-12-25-001/results/uniform_4.png) · [Four-step NePT](runs/2026-12-25-001/results/nept_4.png) · [Reference](runs/2026-12-25-001/results/reference.png)

These cutaway images show the last test room. They display constant radiance per patch, with a common x/(1+x) tone map and gamma 2.2. Measurements use linear patch radiance before display processing.

### 001B · Random transport samples

The exploratory fixed model stalled near 5.5% at 16 steps with 32 samples. This prompted the noise-trained variant and the damped baseline. The primary test informed that decision, so the follow-up checks whether the observation survives a new seed.

| Mean radiance error | Step 2 | Step 4 | Step 8 | Step 16 |
|---|---:|---:|---:|---:|
| Bounce | 39.865% | 22.000% | 9.786% | 5.787% |
| Uniform | 8.567% | 5.841% | 5.823% | 5.742% |
| Anderson(1) | 39.587% | 22.908% | 11.527% | 5.097% |
| Fixed NePT | **7.440%** | 5.627% | 5.595% | 5.533% |
| Damped uniform | 8.567% | 4.460% | **2.678%** | **1.783%** |
| Noise-trained NePT | 8.151% | **4.423%** | 2.839% | 1.877% |

The noise-trained variant reduced step-16 error by about two-thirds compared with fixed NePT. Damping did slightly better and won 56 of 64 paired room/repeat comparisons. Repeats within a room are correlated. They do not constitute 64 independent scenes. The noise-trained variant changed the inputs, coefficient range, horizon and training samples together, so this run cannot attribute the improvement to any one change.

### 001C · Frozen-weight follow-up

[Configuration](runs/2026-12-25-001/validation/run.json) · [Raw measurements](runs/2026-12-25-001/validation/metrics.csv)

| Setting | Learned | Hand-written | Result |
|---|---:|---:|---|
| Fixed, 4 steps | 0.478% | 1.420% uniform | NePT won 16/16 rooms |
| Sampled, 4 steps | 4.530% | 4.627% damped | Small early advantage |
| Sampled, 16 steps | 1.954% | 1.848% damped | Learned won 11/128 paired trials |
| Sampled, 32 steps | 1.430% | 1.276% damped | Damping retained the lead |

The sampled model kept improving beyond its training horizon. This provides one bounded stability check. It does not establish convergence at arbitrary horizons.

### 001D · Wall-clock cost

Windows 11 ARM64, NVIDIA RTX Spark N1X Blackwell, driver 621.47, Python 3.13.17, PyTorch 2.15.0+cu135, NumPy 2.5.5, Pillow 13.0.0. Training both models and running the primary experiment took 50.0 seconds in this run. The [benchmark](runs/2026-12-25-001/benchmark.py) measures the solver on a batch of 16 rooms, with GPU synchronization before and after each trial. Three warm-ups precede ten measured trials. Values are median milliseconds per batch. These timings include sampling setup for stochastic runs and exclude geometry, construction of F and D, reference solutions, scoring, and display.

| Method | Fixed 4 | Fixed 8 | Sampled 16 |
|---|---:|---:|---:|
| Bounce | 0.46 | 0.88 | 4.25 |
| Uniform | 0.69 | 1.28 | 5.87 |
| Anderson(1) | 0.79 | 2.07 | 7.46 |
| Fixed NePT | 6.59 | 12.01 | 26.48 |
| Damped uniform | — | — | 5.13 |
| Noise-trained NePT | — | — | 37.90 |

**The learned solver lost on elapsed time.** Eight uniform steps took 1.28 ms and reached 0.107% error. Four NePT steps took 6.59 ms and reached 0.440%. A small parameter count does not imply low latency. Profiling is needed to separate Python dispatch, GPU launch costs, feature reductions and network evaluation.

### Limits and next experiments

1. **Measure how much learning contributes.** Fit three constant mixing coefficients using the same training rooms and residual loss. Compare with the adaptive network, remove the uniform term, and separately remove momentum. Report time to a fixed error target.
2. **Isolate sampling effects.** Hold architecture and horizon fixed. Train with and without noise. Sweep 4, 8, 32 and 128 samples and compare to damped uniform at equal sample budgets.
3. **Move beyond one room family.** Test open rooms, additional blockers, small light sources and glossy surfaces. Glossy transport will need a directional representation.
4. **Test actual path tracing.** The current solver resamples a dense, precomputed transport matrix. Its storage grows quadratically in patch count. Implement fresh geometric rays and compare against an independent multi-bounce path tracer at equal ray counts and elapsed times. Use an independent high-sample reference to measure discretization and transport-estimation error. No unbiasedness or production-speed claim follows from this run.

### Reproduction and checks

[Setup and commands](README.md) · [Frozen tests](runs/2026-12-25-001/test_nept.py) · [Primary settings](runs/2026-12-25-001/results/run.json)

All four CPU tests passed. They check patch intersections, transport conservation and self-hits, agreement with a direct solve, an analytic uniform-room case, paired noise reproducibility and finite training gradients. Training and the two evaluations ran on CUDA. The local environment uses the existing ARM64 CUDA PyTorch installation through a virtual-environment path file. The other project's environment was left unchanged.

**Archive verification.** Checked all 25 file hashes and the local links in both documents. Reloading both archived checkpoints with the primary configuration reproduced all 7,168 relative radiance error values exactly on this machine. This checks inference replay. It does not establish bitwise reproducibility of retraining.

## 2026-12-25 · 002 · Visual comparison with camera path tracing

[Interactive comparison](comparison/index.html) · [Room 1](comparison/results/side_by_side.png) · [Room 2](comparison/validation/side_by_side.png) · [Python driver](compare.py) · [CUDA integrator](classic.cu)

**Question.** How much image detail is missing when the learned solver has converged closely to its coarse reference? Hold the camera, lamp, reflectances, box dimensions and display mapping fixed. Compare against a continuous-space estimator at the same pixel centers. Keep the archived NePT outputs unchanged.

**Protocol.** Run the local environment's Python interpreter on `compare.py` from NePT. The Python driver compiles the CUDA kernel with PyTorch. Each camera path evaluates 40 diffuse scattering vertices. At each vertex, sample one point uniformly on the ceiling light, test visibility against the box, and continue with a cosine-weighted direction. Add visible emission once at the camera. Later light hits still reflect but their emission is accounted for through explicit light sampling. There is no roulette, filtering or denoising. The finite depth truncates the bounce tail.

The two 384 × 384 cameras use geometry seeds 10138 and 80722. The front wall is cut away for camera rays and participates in subsequent transport. Images at 8, 64, 512 and 2,048 paths per pixel use cumulative samples. The right side uses the four-step NePT render from entry 001. Both use the same exposure, tone map and gamma. The difference PNGs multiply absolute differences in 8-bit display RGB by ten. These are visual aids, not linear radiance errors.

**Checks.** The first long render exposed nonfinite samples near room boundaries. Moving ray origins just inside the room and guarding degenerate sampling directions resolved the failure. Each saved radiance image passed finite and nonnegative checks. Both implementations agreed on the first surface for all 147,456 pixels in each room. That check verifies surface identity, not radiometric accuracy.

**Observation.** The smooth illumination under the lamp and the soft shadow around the base of the box are visibly quantized in NePT. The current representation stores a single radiance per patch. Further solver iterations alone cannot recover variation within a patch. The small errors in entry 001 measure agreement with the discrete system, not this path-traced image. These are visual comparisons at different computational budgets. Neither image is an exact ground truth.

**Next test.** Evaluate per-pixel final gathering from the existing NePT solution and compare it with simply increasing the patch resolution. Count setup work and traced rays for both.

## 2026-12-25 · 003 · Increasing lighting resolution and measuring render time

[Interactive comparison](runs/2026-12-25-003/resolution/index.html) · [Room 1 trials](runs/2026-12-25-003/resolution/results/timings.json) · [Room 2 trials](runs/2026-12-25-003/resolution/validation/timings.json) · [Driver](resolution.py) · [Transport kernel](refine.cu)

**Question.** Can finer lighting patches resolve the smooth gradients and contact shadows from entry 002, and how long does each complete render take? Keep the two rooms, camera, 384 × 384 output, lamp, colors, exposure and frozen four-step model unchanged. Split each original patch into 1 × 1, 4 × 4, 8 × 8 or 16 × 16 equal squares. This preserves the exact box and lamp boundaries. The highest setting has 136,704 patches including the box, up from 534.

**Transport change.** A dense float32 matrix for 136,704 patches would occupy 74.75 GB. Instead, build a list of first-hit indices using 4,096 cosine-weighted rays per patch and reuse that list to compute the mean incoming radiance. This uses 2.24 GB for the largest list. Each ray samples two coordinates on the patch and two for direction. The base set is a scrambled four-dimensional Sobol sequence with seed 123, shifted separately per patch. This reduces sampling noise. All grid sizes in this entry use this same method, including the rerun at 9 × 9. The original PyTorch random samples in entry 001 differ. The classic integrator still uses pseudorandom paths and explicit lamp sampling. No filtering, interpolation, final gathering or retraining was used.

**Timing protocol.** Each entry is the median of seven synchronized single-room wall-clock measurements in milliseconds on the RTX Spark N1X. The final measurements follow an exploratory three-trial pass. Each NePT render constructs refined material arrays, finds the camera patches, rebuilds the entire hit list and direct lighting, solves four steps, shades the camera, applies the shared display curve and copies the pixels to CPU memory. The classic path tracer performs 40 scattering steps per path and includes accumulation, display conversion and transfer. The scene and camera rays are prepared for both before measurement. Loading the weights, creating the common Sobol sequence, compilation, warm-ups, reference renders, validation, scoring and PNG compression are excluded. The solver timings in 001D excluded transport construction and used batches of 16, so they address a different question.

**Error protocol.** In each room the reference is a separate run of the classic tracer at 8,192 paths per pixel with starting path offset 4,096. The measured classic renders use the first 8 to 2,048 paths. The path indices do not overlap with the reference. Compute the relative L2 norm of the difference in linear camera RGB over pixels whose first surface is outside the lamp. This excludes the bright emitter and includes both reflected direct and indirect light. Unlike entry 001, the reference is a finite-depth Monte Carlo estimate in continuous space. Noise in that estimate affects all errors below. Timing trials reuse the sample sequences, so these are seven timing measurements of one image per setting.

| Method | Room 1 ms | Room 1 error | Room 2 ms | Room 2 error |
|---|---:|---:|---:|---:|
| Classic 8 paths/pixel | 1.86 | 21.636% | 4.35 | 20.976% |
| Classic 64 | 17.01 | 7.629% | 20.70 | 7.439% |
| Classic 512 | 139.82 | 2.789% | 149.84 | 2.718% |
| Classic 2,048 | 651.61 | 1.490% | 641.09 | 1.446% |
| NePT 9 × 9 | 21.45 | 9.085% | 28.37 | 6.571% |
| NePT 36 × 36 | 31.70 | 2.876% | 31.43 | 2.232% |
| NePT 72 × 72 | 85.81 | 1.774% | 98.58 | 1.521% |
| NePT 144 × 144 | 311.05 | 1.337% | 316.36 | 1.251% |

**Time breakdown.** In the median 144 × 144 trial for Room 1, setup took 86.11 ms, four solver updates took 222.47 ms, and output took 2.47 ms. Room 2 took 85.17, 228.84 and 2.36 ms respectively. The largest NePT grid ranged from 306 to 323 ms across both rooms. The 2,048-path tracer ranged from 582 to 864 ms. Clocks and competing system activity were uncontrolled.

**Checks.** Each refined camera mapped back to the exact parent patch of the original camera at every pixel. For the new 9 × 9 samples a dense matrix reconstructed from the same rays produced matching solver output within the configured float tolerances. All grid sizes preserved a constant input field. Of 559,939,584 rays at 144 × 144, eight in Room 1 and four in Room 2 hit excluded boundary cells. They were skipped and each average used the valid hit count. The two 2,048-path images matched entry 002 byte for byte. All four CPU tests passed.

**Decision.** The 144 × 144 images largely resolve the block boundaries seen in 002. The 72 × 72 setting is a useful preview under 100 ms in both median trials. At 144 × 144, NePT took about half as long as 2,048-path rendering and measured slightly lower error on these two views. This compares two entire algorithms with different sampling and reuse strategies. It does not isolate how much speed comes from the network. Repeat with the same hit lists and the uniform solver, then measure time to a fixed error across a broader range of scenes.

To rerun from the project root, use `.\.venv\Scripts\python.exe resolution.py`. It writes fresh images and JSON into the working resolution folder. The archived viewer and measurements above are a snapshot of this run.

## 2026-12-25 · 004 · Isolating the neural update

[Interactive comparison](runs/2026-12-25-004/ablation/index.html) · [Coefficients](runs/2026-12-25-004/ablation/coefficients.json) · [64-room curves](runs/2026-12-25-004/ablation/patches.csv) · [Room 1](runs/2026-12-25-004/ablation/results/run.json) · [Room 2](runs/2026-12-25-004/ablation/validation/run.json)

**Question.** How much of the result from entry 003 depends on the trained network running during rendering? Hold the transport, materials, camera, initial state, direct light, nonnegativity constraint and number of updates fixed. Change only the rule that mixes the residual, previous step and uniform correction. Use the original 867-parameter checkpoint without additional training.

**Matched controls.** For each high-resolution room, allocate a single 4,096-hit list per patch and reuse that exact buffer for all methods. No new samples enter the solve. The original 9 × 9 tests likewise share one dense transport matrix per room. The untrained model starts with zero output logits, so its correction is r + 0.5 C. Plain bounce uses r. Hand-written uniform uses r + C.

Fit the three constant multipliers and the six-step schedule separately on the original 32 training rooms using the original six-step log residual loss, 250 Adam updates, gradient clipping and learning rate. The six-step schedule repeats its last triple after step six. The fitted constant multipliers are 1.06151 for the residual, 0.04166 for the previous update and 0.94541 for the uniform correction.

The **frozen schedule** instead averages the live network's three coefficients over the training rooms and RGB channels at each iteration. At four steps this requires only 12 scalars. It retains information learned by the network while removing all inference and input dependence at render time. It is the strongest control by mean four-step error. The independently fitted schedules test what can be learned without a neural network at any stage.

### Accuracy at four steps

| Update | Mean patch error, 64 rooms | Fresh 32 only | Image error, Room 1 | Image error, Room 2 |
|---|---:|---:|---:|---:|
| Plain bounce | 21.220% | 21.300% | 33.650% | 35.309% |
| Untrained network | 2.760% | 2.796% | 4.427% | 4.599% |
| Uniform | 1.430% | 1.490% | 2.114% | 2.137% |
| Three fitted constants | 0.858% | 0.916% | 1.618% | 1.581% |
| Fitted step schedule | 0.801% | 0.860% | 1.574% | 1.528% |
| Frozen schedule | 0.736% | 0.793% | 1.523% | 1.459% |
| Adaptive NePT | 0.505% | 0.551% | 1.337% | 1.251% |

The patch metric is mean relative L2 error over reflected RGB radiance versus the float64 fixed point on 9 × 9 walls. The previous 32 test rooms and 32 new geometry seeds 150123–150154 use the same room generator. NePT beat uniform in 64/64 rooms and the frozen schedule in 62/64. Its mean patch error was 31.4% lower than the frozen schedule and 64.7% lower than uniform.

The last two columns compare 144 × 144 wall grids against the independent 8,192-path images from entry 003 using linear RGB on non-emitter pixels. The adaptive model cut error relative to frozen by 12.2% and 14.3%. In absolute terms the reductions were 0.186 and 0.208 percentage points. Even the converged patch solution had 1.191% and 1.069% image error. The reference has sampling noise and the patch representation has its own approximation error.

**Visible effect.** After tone mapping, 99.48% and 99.93% of pixels differed by at most one 8-bit level in every channel between frozen and adaptive. The maximum channel differences were 3 and 2. The viewer optionally multiplies the absolute display RGB difference by 60 to make it visible.

### Runtime and exact replay

[Room 1 paired timings](runs/2026-12-25-004/ablation/results/paired.json) · [Room 2 paired timings](runs/2026-12-25-004/ablation/validation/paired.json)

The first timing pass used seven trials after one warm-up with the order shuffled per round. Wall times varied considerably during the run. A follow-up paired four solves per round, alternating forward and reverse order over ten measured rounds after one warm-up. Time includes the synchronized solver, including transport gathers, and excludes constructing the shared hit list, reference, scoring and display. The ratios below are medians of within-round ratios, so they can differ from ratios of the separate medians.

| Solver | Room 1 median ms | Room 2 median ms | NePT time divided by this time, paired |
|---|---:|---:|---|
| Adaptive, 4 steps | 298.6 | 245.8 | 1.000 / 1.000 |
| Exact replay, 4 steps | 268.4 | 219.9 | 1.143 / 1.148 |
| Frozen, 4 steps | 254.5 | 238.0 | 1.189 / 1.122 |
| Uniform, 5 steps | 327.7 | 289.7 | 0.939 / 0.915 |

**Exact replay** captures the actual four per-channel triples for the test room and applies them again without feature computation or inference. Both replayed outputs matched the original patch tensors exactly. This diagnostic requires a previous neural solve for that same input. It isolates the cost of obtaining the coefficients, including reductions and dispatch. It cannot replace the neural model on a new input.

At a 1.5% image error threshold, the adaptive solver took four steps in both rooms. Uniform required five, and frozen required five in Room 1 and four in Room 2. The threshold is close to frozen's fourth-step error and was chosen after seeing entry 003. At 1.6%, both frozen and adaptive reach the target in four steps in both rooms. Treat the timing differences as specific to these conditions.

**Decision.** The learned input dependence improves early convergence, especially compared with the hand-written correction. The reusable frozen schedule provides nearly the same displayed image for these two rooms. The large advantage versus plain bounce depends heavily on the shared physics approximation. Entry 003 does not establish a twofold speedup from neural inference. The next useful test is a broader set of high-resolution rooms, with multiple light sizes, more occlusion and preselected error targets.

**Reproduction.** From the NePT root run the local Python interpreter on [controls.py](controls.py), [ablation.py](ablation.py) and [paired.py](paired.py), in that order. The [snapshot](runs/2026-12-25-004/) preserves the outputs and sources. Both adaptive images reproduced entry 003 exactly. The four CPU tests passed after refactoring the shared scene setup. The high-resolution patch references reached maximum residual below 0.000002 within 24 iterations.

## 2026-12-25 · 005 · Does the network help more when light has to travel around a partition?

[Interactive images](runs/2026-12-25-005/complexity/index.html) · [Rear lamp measurements](runs/2026-12-25-005/complexity/doorway/10138/run.json) · [Front lamp measurements](runs/2026-12-25-005/complexity/doorway/80722/run.json) · [Geometry](layouts.py) · [Experiment](complexity.py) · [Timing](complex_time.py)

**Finding.** The network made a larger visible difference in the divided room. With the rear lamp, the mean absolute change between frozen and adaptive four-step images grew from 0.157 to 2.269 levels per 8-bit channel. The fraction of pixels changing by more than one level in at least one channel grew from 0.52% to 82.48%. The improvement in relative image error was larger too. The four-step percentage reduction in the underlying patch error did not increase consistently.

### Design

Keep the original checkpoint and the frozen schedule from 004. No training or coefficient adjustment. Extend the existing intersection and shadow tests to consider all boxes and pick the nearest hit. Construct patches only at solid-air interfaces, so surfaces buried at contacts do not participate. Compare three layouts.

- The simple control has one box, as in 004.
- The gallery has four staggered rectangular plinths with varied heights. The two in front partially obscure the back of the room.
- The divided room keeps those four plinths in place and adds two wall segments and a lintel. Light crosses the partition through the central doorway or a narrow opening above it.

All surfaces remain diffuse. Within each seed, match the lamp, color palette, camera and exposure across layouts. Every extra object uses the original box material. The two high-resolution seeds differ in material as well as lamp position, so comparisons across seeds cannot isolate lamp position alone. The gallery versus doorway comparison under one seed isolates the added partition most directly. Use a single shared list of 4,096 hits per patch for all methods in a given scene.

### Matched high-resolution images

Each image is 384 × 384 with 144 × 144 lighting patches per wall. Image errors use non-emitter linear RGB relative to an 8,192-path, 40-vertex camera reference. Simple images and scores come from 004. The newer layouts have 150,016 and 178,176 exposed patches. All four-step adaptive and frozen renders matched the rerender in the timing script byte for byte.

| Layout and lamp | Frozen at 4 | Adaptive at 4 | Relative reduction | Frozen at 8 | Adaptive at 8 |
|---|---:|---:|---:|---:|---:|
| Simple, rear | 1.523% | 1.337% | 12.2% | 1.191% | 1.191% |
| Gallery, rear | 2.170% | 1.797% | 17.2% | 1.209% | 1.203% |
| Doorway, rear | 15.867% | 12.520% | 21.1% | 4.404% | 2.174% |
| Simple, front | 1.459% | 1.251% | 14.3% | 1.069% | 1.069% |
| Gallery, front | 1.828% | 1.540% | 15.8% | 1.092% | 1.086% |
| Doorway, front | 6.017% | 4.830% | 19.7% | 1.975% | 1.645% |

With the lamp behind the partition, both solvers initially overlight the foreground. At step two, adaptive was actually worse at 37.14% versus 34.72%. It overtook frozen at step three. At step eight it had 50.6% less image error. Even a converged patch solve measured about 1.54% and 1.57% camera error in the two divided rooms. This limits how much the update rule alone can improve the final image.

### Broader solver check

Use 64 matched seeds 220123–220186 on all three layouts, each with bright material sampling, 9 × 9 wall grids and Sobol hit lists. These vary the lamp and albedo. The original control also varies its one box position. The two new layouts are fixed. This is 192 conditions across three layout families. Error is the mean per-case relative L2 difference in reflected patch radiance from a float64 fixed point on the same transport matrix. These seeds and sampling settings differ from 004.

| Layout | Uniform at 4 | Frozen at 4 | Adaptive at 4 | Absolute reduction vs frozen | Relative reduction |
|---|---:|---:|---:|---:|---:|
| Simple | 2.141% | 1.131% | 0.786% | 0.345 points | 30.5% |
| Gallery | 3.078% | 1.898% | 1.433% | 0.465 points | 24.5% |
| Doorway | 10.327% | 7.775% | 5.781% | 1.994 points | 25.6% |

Adaptive won all 64 comparisons per layout at step four. Absolute error reduction grew with difficulty. Percentage reduction in the patch metric was largest in the simple room. The image metric emphasizes camera-visible regions and includes sampling and discretization errors. The two metrics answer different questions.

### Does the improvement save time?

The live network still costs time per step. In the divided room the median four-step solve took 322 ms versus 291 ms with the rear lamp, and 377 ms versus 354 ms with the front lamp. These timings exclude the common setup and output. Each uses six alternating trials after one warm-up.

For a separate exploratory comparison, select the first iteration reaching 2% image error from the recorded curves. This threshold was chosen after seeing the curves and sits above the observed error floor. Time a fresh render through that iteration, including hit-list construction, direct light, all updates, display conversion and GPU-to-CPU copy. Exclude compilation, score computation, reference images and disk writes. Alternate execution order for six paired trials after one warm-up.

| Divided room | Frozen steps and median | Adaptive steps and median | Adaptive faster |
|---|---:|---:|---:|
| [Rear lamp](runs/2026-12-25-005/complexity/doorway/10138/target.json) | 12 · 780 ms | 9 · 700 ms | 6/6 trials |
| [Front lamp](runs/2026-12-25-005/complexity/doorway/80722/target.json) | 8 · 537 ms | 7 · 523 ms | 4/6 trials |

**Decision.** Keep the adaptive model for difficult indirect lighting experiments. Its runtime advantage at the rear lamp was about 10% at the selected target. The front-lamp timing difference was inconsistent. The model still outputs one global triple per color channel. Testing whether distinct regions need different updates is a natural follow-up.

**Reproduction.** Run the local Python interpreter on `complexity.py` then `complex_time.py` from the project root. The [snapshot](runs/2026-12-25-005/) contains the code, curves, images and timing trials. The two original 2,048-path images remained byte-identical with the updated CUDA kernels. An independent NumPy ray-box check matched all camera object IDs for the new scenes. The dense direct-light and row-sum checks, constant-field checks and four CPU tests passed.

## 2026-12-25 · 006 · Reusing lighting as the ceiling lamp moves

[Interactive benchmark](runs/2026-12-25-006/temporal/index.html) · [Temporal solver](temporal.py) · [CUDA Graph timing](temporal_graph.py) · [Path-traced spot checks](temporal_check.py)

**Finding.** At the original 144 × 144 lighting grid the previous frames saved roughly three quarters of the solve time during smooth motion. With a 72 × 72 grid, the divided room rose from 14.9 to 67.8 FPS on average. It still missed 15 of 144 frame deadlines and took 84.3 ms to reset after an abrupt light jump. The 36 × 36 option met every motion deadline in both rooms at lower spatial detail.

### Experiment

The camera stays fixed at 384 × 384. The original room and the divided room from entry 005 use seed 10138. The ceiling lamp advances half a 144-grid patch per frame, travels 1/12 of the room depth in 24 frames, and returns in another 24. Fractional coverage moves the emitter continuously on every grid. A scripted jump of 64 fine cells then tests a full history reset. Geometry is static. Both arms use the same precomputed 4,096-hit lists, materials and trained weights.

In both arms, each update gathers incoming light from the sum of emission and reflected radiance, using linearity to avoid a separate direct-light gather. A fresh solve starts at zero each frame, taking four steps for the simple room or nine for the divided room. The temporal solver resets residual and momentum state each frame, carrying forward only the reflected radiance history. After an initial full solve, the simple room reuses the last solution and takes one update. The divided room extrapolates twice the last solution minus the previous one, clamps negatives to zero and takes two updates. The jump is flagged by the benchmark. Detection of cuts or changes in geometry is not implemented.

### Selecting a stable update

An initial 144 × 144 sweep ran without graph capture. A 1% maximum error criterion used relative L2 error in linear reflected radiance at visible non-ceiling pixels, against the converged solution for that same grid. The reference uses the linearity of the fixed point in emission. It interpolates full solutions between adjacent aligned lamp positions, stopping each solve at a maximum absolute residual below 0.000002. The benchmark never uses those reference solutions to initialize the solver.

- Simple room, one-step reuse reached 20.5 FPS versus 5.4 FPS fresh and peaked at 0.291% error.
- Divided room, one-step reuse reached 18.0 FPS but exceeded 1% error on 41 of 48 motion frames. Two-step extrapolation reached 9.4 FPS versus 2.1 FPS fresh and peaked at 0.958% error.
- One-step extrapolation was unstable in both rooms. Its worst error exceeded 48% in the simple room and 17,000% in the divided room. Do not use that variant.

These choices were made on the test trajectory. Treat this as an exploratory benchmark. Longer sequences, different motion speeds and moving objects remain untested.

### Matched CUDA Graph measurements

Both arms use CUDA Graphs to reduce Python launch overhead. The two smaller grids ran three cycles (144 motion frames), the full grid ran one cycle (48 frames). The two arms alternate order. Each frame timing includes setting the lamp position, lighting updates, history bookkeeping, shading, tone mapping and copying RGB pixels to the CPU. It excludes compilation, one-time geometry setup, scoring, file writes and any game loop or display presentation. Motion FPS is 1,000 divided by mean milliseconds per frame during smooth movement. Sequence FPS includes initialization, the flagged jump and three subsequent frames. GPU clocks and system load were uncontrolled.

| Room and grid | Fresh FPS | Temporal FPS | Speedup | Temporal 95th percentile | Within 16.67 ms | Sequence FPS |
|---|---:|---:|---:|---:|---:|---:|
| Simple 36 | 207.4 | 411.4 | 1.98× | 3.77 ms | 144/144 | 402.7 |
| Simple 72 | 34.7 | 125.6 | 3.62× | 9.23 ms | 144/144 | 121.1 |
| Simple 144 | 6.3 | 24.6 | 3.93× | 46.19 ms | 0/48 | 22.2 |
| Divided 36 | 85.2 | 255.1 | 2.99× | 5.44 ms | 144/144 | 247.8 |
| Divided 72 | 14.9 | 67.8 | 4.55× | 17.38 ms | 129/144 | 64.2 |
| Divided 144 | 2.3 | 9.7 | 4.21× | 113.35 ms | 0/48 | 8.8 |

All selected temporal modes stayed within the 1% same-grid criterion during motion. That criterion does not include the error from using a coarser grid. At the turn in the divided room, mean absolute RGB error against an 8,192-path reference was 1.004, 0.857 and 0.809 levels out of 255 for the three grids. One frame after reversal, the 72-grid temporal image was slightly worse than a fresh solve (1.016 versus 0.980). The spot checks cover frames 0, 24 and 25 and include the ceiling.

**Decision.** Keep 72 × 72 for further timing experiments and 36 × 36 as a fast fallback. The main outstanding latency spikes are abrupt resets and geometry changes. A sustained 60 FPS game with moving geometry has not been demonstrated.

**Reproduction.** In the local Python environment run `temporal.py`, `temporal_graph.py`, the following full-grid replay, then `temporal_check.py`. The first two programs share the lighting solver. The archived viewer uses the recorded results.

```python
from temporal_graph import benchmark, configure, res
res.initialize()
for name in ("simple", "doorway"):
    configure(name)
    benchmark(name, 16, 1)
```

[All per-frame records](runs/2026-12-25-006/temporal/) · [Spot checks](runs/2026-12-25-006/temporal/display_errors.json) · [Tests](test_temporal.py). Eight CPU tests passed. The initial fused solve matched the separate direct and indirect calculation, the graph's initial output matched the eager solver, and the initial classic camera renders matched entry 005 byte for byte.

## 2026-12-25 · 007 · Cornell box with diffuse textures and reflective metals

[Interactive comparison](runs/2026-12-25-007/cornell/index.html) · [NePT still](runs/2026-12-25-007/cornell/quality/nept_6.png) · [Path-traced still](runs/2026-12-25-007/cornell/quality/classic.png) · [Still timings](runs/2026-12-25-007/cornell/quality/run.json) · [Moving light at 128 samples](runs/2026-12-25-007/cornell/motion_128/run.json)

**Goal.** Test the existing learned diffuse solver in a room with direction-dependent reflections. The scene has vermilion and jade side walls, a veined tile floor with grout, a walnut slat pattern, cream and navy plinths, and four spheres. The silver sphere is a smooth mirror. The gold, blue and copper conductors use isotropic GGX visible-normal sampling with roughness parameters 0.145, 0.245 and 0.075. The wood and tile patterns change reflectance on flat surfaces. The front wall is cut away for the camera and visible in reflections.

**Implementation.** [Scene and driver](cornell.py) · [Material transport](cornell.cu) · [Camera integrators](cornell_view.cu) · [Motion benchmark](cornell_motion.py).

The neural network and its weights are unchanged. For each outgoing cosine-weighted ray from a diffuse patch, the CUDA kernel traces up to eight metal reflections until it reaches another diffuse patch. It stores the resulting patch index and an 8-bit weight for each color channel. Absorbed paths contribute zero. Each NePT update gathers the weighted radiance from these cached paths. Camera rays trace their own metal reflections and use bilinear interpolation of the incident diffuse lighting at their first diffuse surface. The material texture is evaluated at the actual hit. This is a hybrid renderer. The learned part chooses diffuse solver updates, while geometric ray tracing and the conductor model handle glossy reflections.

The classic reference traces up to 32 vertices with explicit ceiling-light sampling at diffuse hits, emission after specular hits and Russian roulette from the fifth vertex. Both branches use the same geometry, procedural albedo, materials, camera jitter and filmic display curve. The reference uses a finite sample budget and shares the material implementation. It is a cross-check of the cached approximation.

### Still comparison

The 768 × 768 test has 142,848 diffuse patches, 144 × 144 per wall and 4,096 transport rays per patch. The cached solver used 2,048 camera samples per pixel. The classic branch used 8,192. Five ambiguous boundary hits were assigned zero weight out of 585,105,408 rays. The following are single measurements. Setup is charged to each cached image. The two branches have different sampling budgets.

| Method | Time including setup | Relative linear RGB error |
|---|---:|---:|
| Adaptive, 6 steps | 657 ms | 1.8422% |
| Frozen, 6 steps | 615 ms | 1.8430% |
| Adaptive, 12 steps | 879 ms | 1.8426% |
| Classic path tracer | 6,063 ms | Reference |

The error mask excludes reference pixels with any linear channel at least 8, including bright lamp reflections. Across all displayed pixels the mean absolute channel difference between six-step NePT and the reference was 1.06 levels out of 255. Adaptive and frozen six-step images matched exactly at 97.36% of pixels. Additional solver steps and live adaptation had little effect at this budget. The glossy highlights retain some sampling noise.

### Moving light

The camera and geometry stay fixed at 384 × 384, with 72 × 72 patches per wall and 1,024 transport rays per patch. This is a lower transport budget than entry 006. A ceiling lamp moves 1/12 of the room depth and returns, repeated for three cycles. A full initial solution seeds history. Compare six fresh learned steps with one learned step starting from the previous reflected radiance. Both paths use CUDA Graphs, the same cached links and a new view evaluation every frame. Timing includes the light change, solving, tracing reflections, display conversion and copying to CPU. It excludes initial setup, compilation, validation and presentation.

| Camera samples per pixel | Fresh FPS | Temporal FPS | Temporal p95 | Within 16.67 ms |
|---|---:|---:|---:|---:|
| [32](runs/2026-12-25-007/cornell/motion/run.json) | 64.9 | 275.9 | 6.55 ms | 143/144 |
| [128](runs/2026-12-25-007/cornell/motion_128/run.json) | 47.9 | 133.4 | 14.69 ms | 142/144 |

The first 32-sample trial averaged 215 FPS with reuse. The table uses the rerun with the same validation and output code as the 128-sample test. System load varied. Peak relative diffuse patch error against converged same-grid lighting was 0.338% with reuse and 0.066% fresh. This metric excludes the camera's glossy sampling noise. The 128-sample result is a useful preview with visible grain. These short tests cover static geometry and smooth lighting changes only.

**Checks.** An exactly axis-parallel camera ray passed a zero component to the previous wall-distance calculation. This led to an invalid hit during the first high-resolution attempt. The shared intersection routine now excludes parallel axes from the nearest-wall test. The regression test checks finite bounded pixels including the failing sample pattern. The geometry test checks sphere clearance and contacts. All ten tests passed. The initial captured preview matched eager rendering exactly.

**Reproduction.** Run the local environment's Python on `cornell.py --quick`, `cornell.py`, `cornell_motion.py --spp 32` and `cornell_motion.py --spp 128`. The [archive](runs/2026-12-25-007/) preserves the scene, source, comparison images, timings and tests.

## 2026-12-25 · 008 · Moving reflective objects

[Interactive comparison](runs/2026-12-25-008/moving_objects/index.html) · [All four moving](runs/2026-12-25-008/moving_objects/128/all.mp4) · [Silver only](runs/2026-12-25-008/moving_objects/128/silver.mp4) · [Stationary](runs/2026-12-25-008/moving_objects/128/static.mp4) · [Repeated timings](runs/2026-12-25-008/moving_objects/128/repeat.json)

**Result.** At 128 camera samples per pixel, moving all four spheres reduced throughput by 53% in both the first test and a longer control experiment. Mean frame time roughly doubled. Rebuilding the cache with every sphere stationary reproduced nearly all of the slowdown.

### Protocol

Use the same Cornell room, moving ceiling lamp, 384 × 384 output, 72 × 72 lighting grid per wall, 1,024 transport rays per patch and original learned weights as entry 007. The 144-frame trajectory moves the silver sphere across the foreground. In the four-object case the copper sphere also moves on the floor while gold and blue travel on their plinths. The trajectories are prescribed, with sphere separation and support checked every frame. The geometry is isotropic, so rotation does not affect the surface appearance. The lamp completes three cycles per trajectory. The camera and diffuse geometry stay fixed.

The static arm reuses the same lighting links throughout. The other arms recompute 36,569,088 weighted links on every frame in preallocated buffers, using the current sphere positions. The diffuse patches are stationary, so the previous reflected radiance remains a valid initial guess. All arms apply one NePT update per measured frame and trace the camera reflections again. That means the result covers moving conductors. Moving diffuse meshes would also need a way to transfer their patch history.

Each arm owns separate GPU buffers and a captured CUDA Graph. Timings include applying precomputed transforms, updating the light, any rebuild, solving, tracing the view, tone mapping and copying pixels to the CPU. Setup, warm-up, reference solves, video encoding and playback are outside the measurements. The video files contain the original 144 frames at 30 FPS. The interactive preview plays alternate frames at 15 FPS.

### Initial run

All six execution orders occur equally often. The [128-sample](runs/2026-12-25-008/moving_objects/128/run.json) and [32-sample](runs/2026-12-25-008/moving_objects/32/run.json) runs each measured 144 frames per condition.

| Samples per pixel | Stationary | Silver moving | All moving | All within 16.67 ms |
|---|---:|---:|---:|---:|
| 128 | 129.2 FPS | 67.8 FPS | 61.3 FPS | 110/144 |
| 32 | 272.7 FPS | 82.9 FPS | 88.8 FPS | 127/144 |

Reducing view samples leaves the transport rebuild unchanged. At 13 poses per condition, compare the one-step result to a 24-step solve on the current geometry, checking a maximum residual below 0.000002. Peak relative diffuse patch error was 0.337% stationary, 0.368% for silver only and 0.781% for all four. This checks temporal lag on the same sampled transport. It does not measure path-tracing or display error. At every sampled pose, the recorded view matched a fresh view evaluation and the moving link gather matched a fresh rebuild exactly.

### Forced-rebuild control

At 128 samples, repeat the same trajectory three times per condition for 432 frames. Rotate through all 24 orderings of the four arms. The extra arm keeps every sphere still and recomputes all links anyway. Its output matched the static cached arm byte for byte in every frame.

| Condition | Mean frame time | p95 | Average FPS | Within 16.67 ms |
|---|---:|---:|---:|---:|
| Stationary, cached | 5.57 ms | 8.79 ms | 179.6 | 428/432 |
| Stationary, forced rebuild | 11.87 ms | 18.55 ms | 84.2 | 401/432 |
| Silver moving | 11.95 ms | 19.66 ms | 83.7 | 399/432 |
| All moving | 11.79 ms | 17.47 ms | 84.8 | 404/432 |

Throughput varied with machine conditions. Four moving objects averaged 72.0, 85.5 and 102.1 FPS in the three passes. The paired static rates were 145.4, 184.8 and 226.3 FPS. The difference between one and four moving spheres is small compared to this variation. The average clears 60 FPS, but the 28 missed deadlines in the longer run matter for smooth playback.

**Next experiment.** Compare full rebuilds against updating only links whose paths intersect a moving sphere's swept bounds. Include secondary reflections and previously occluded rays, then verify against a fresh rebuild before comparing frame times.

**Reproduction.** Run [moving_objects.py](moving_objects.py) with `--spp 128` and `--spp 32`, then [motion_cost.py](motion_cost.py). FFmpeg encodes the videos after timing. The [snapshot](runs/2026-12-25-008/) preserves the sources and results. All twelve tests passed and the six MP4s decoded to 144 frames each.

## 2026-12-25 · 009 · Selective updates for moving spheres

[Interactive comparison](runs/2026-12-25-009/selective_results/index.html) · [Four moving](runs/2026-12-25-009/selective_results/main/all.json) · [One moving](runs/2026-12-25-009/selective_results/main/silver.json) · [Rendered video](runs/2026-12-25-008/moving_objects/128/all.mp4)

**Decision.** Use selective updates for motion on fixed supports when the extra index fits in memory. At 128 camera samples per pixel, four moving spheres gained 36.7% in average FPS and one gained 74.4%. All timed frames matched full rebuilds exactly. Fixed diffuse geometry and known moving objects are important assumptions here.

### Method

The test repeats the 144-frame moving-lamp and sphere paths in 008. Each 384 × 384 frame uses a 72 × 72 wall grid and 1,024 samples per diffuse patch. Both arms use one learned update with the previous reflected radiance. The baseline rebuilds all 36,569,088 cached light paths every frame. Both arms recalculate the view and its glossy reflections.

The [index builder](selective.cu) follows paths through the stationary scene with the moving spheres removed. For each moving sphere it divides a bounded horizontal region into 4 × 4 cells. A bit identifies any path segment that could meet the sphere while its center is in a cell. Each test expands the radius by half the cell diagonal and a numerical margin. Segments after stationary reflections count too. This index requires no future frames.

At runtime the GPU combines masks from both the previous and current cells for every indexed sphere, including a momentarily stationary member that could reflect light toward another sphere. This covers both newly occluded and newly exposed paths. The [CUDA update](selective_tile.cu) packs candidate indices in shared memory in groups of 1,024 paths, retraces the candidates with the original sample indices, and writes only changed hit IDs or RGB weights. A prototype used a global queue. Shared memory avoided a separate 146 MB queue and improved the four-object pilot timings.

The index is conservative. With four spheres moving, the kernel checked 25.25% of paths and 11.13% had a changed ID or weight. With silver alone, it checked 8.78% and 3.72% changed. A link can intersect a moving object yet end up with the same quantized result. The remaining work includes masking, retesting, gathering the lighting across all links and tracing the view.

### Matched measurements

After a separate verification pass, alternate full and selective renders for three cycles, 432 frames per method and motion condition. Average FPS is 1,000 divided by mean synchronized milliseconds. Include transforms, cache maintenance, lighting, view, tone mapping and CPU transfer. Exclude graph capture, index setup, validation and encoding. The moving trajectories and cache resolution are unchanged across camera sample budgets.

| Camera samples | Motion | Full FPS | Selective FPS | Mean ms, full → selective | Selective p95 | Selective within 16.67 ms |
|---|---|---:|---:|---:|---:|---:|
| 128 | One | 93.9 | 163.8 | 10.65 → 6.11 | 7.58 ms | 432/432 |
| 128 | Four | 82.1 | 112.2 | 12.18 → 8.91 | 10.67 ms | 432/432 |
| 32 | One | 117.9 | 238.6 | 8.48 → 4.19 | 4.92 ms | 432/432 |
| 32 | Four | 115.4 | 171.8 | 8.66 → 5.82 | 7.32 ms | 432/432 |

At 128 samples the separately timed cache update alone fell from 5.39 to 2.82 ms with four spheres and from 6.29 to 1.56 ms with one. Index construction took 34.25 ms for four and 31.63 ms for one in this run. Extra GPU tensors used 292.55 MB and 73.14 MB respectively. A separate video export run with all spheres moving met 143 of 144 deadlines. Timings vary with system load. These results measure the renderer alone.

### Correctness and limits

- Compared every cached destination, weight, reflected-light tensor and display pixel at each pose of both 144-frame sequences. All matched. Timed renders were also pixel-identical across all four benchmark conditions. Both 128-sample MP4s matched the prior full-rebuild exports byte for byte.
- An early paired test found a radiance mismatch even though the link arrays agreed. The replay function now retains the lamp closure, model and update callback so CUDA Graph buffers stay alive. Six frames per trajectory were also checked against direct solver calls. Compare the matched timings above instead of combining separate historical measurements.
- The implementation retraces every link for transitions outside the indexed bounds, height or radius changes, or movement of a sphere treated as stationary. Rebuild the index when changing geometry of diffuse surfaces, the patch layout or sampling pattern. This experiment does not demonstrate arbitrary deforming meshes.
- All fourteen tests passed, including jumps, mixed movement, fallback and partial tiles. The 32-sample timing pass reused the same transport configuration and omitted the separate full-link pass.

**Reproduction.** Run [selective_bench.py](selective_bench.py) with default options, then with `--label preview --spp 32 --timing-only`. Run [moving_objects.py](moving_objects.py) with `--selective --spp 128` for video output. The original full-rebuild mode remains available without the flag. [Snapshot](runs/2026-12-25-009/).

## 2026-12-25 · 010 · Model shape, temporal stability and camera sampling

**Decision.** Start the [live viewer](live.py) in selective mode with the 42-parameter temporal model and 32 or 256 camera samples per pixel. Retain the original algorithm on A, the cache update toggle on M and pause on Space. All sphere geometry, materials, motion and lighting remain unchanged. [Run snapshot](runs/2026-12-25-010/).

### Neural architecture

The original 7 → 24 → 24 → 3 network (867 parameters) computes spatial statistics and three corrections on every iteration. In the one-step motion test its inner iteration starts with zero previous residual and step. The new [model](motion_model.py) maps mean and spatial standard deviation of diffuse reflectance per channel through one SiLU layer to two coefficients. For this fixed material set it runs once at startup. The baseline network still supplies the common six-step initialization. Recompute the new coefficients if diffuse materials change.

The first coefficient extrapolates from two previous reflected-light estimates. One transport gather evaluates this guess with current emission and geometry. The second coefficient scales the room-wide residual correction by reflectance divided by one minus mean reflectance. Blend 80% of that corrected value with 20% of the guess, then enforce nonnegativity.

**Training.** Used 32 original 6 × 6 training rooms with 1,024 transport samples per patch, seeds 123–154. A second lamp footprint per room uses seeds 6123–6154. Interpolated the converged discrete solutions at the two endpoints to supervise 11 transitions including a stop and reversal. Both networks ran 160 Adam updates at 0.025 with seed 123 and undamped training. This uses reference supervision, a change from the original residual-only training. No moving Cornell images were training targets.

**Failure and selection.** [Undamped predictions](model_results/undamped.json) were unstable in the 144-frame Cornell loop. The small model reached 173.5% peak patch error. Retained its weights and tested relaxation factors 0.7, 0.8 and 0.9. The middle setting gave the lowest peak and mean errors. This motion sequence therefore served as a tuning set. Stability on unrelated scenes or camera cuts remains open.

| One gather per frame, uniform 128 spp | Mean patch error | Peak | Mean RGB RMSE vs matched camera samples | FPS |
|---|---:|---:|---:|---:|
| Original | 0.487% | 0.781% | 0.455 | 112.7 |
| Linear prediction, damped, no network | 0.487% | 0.774% | 0.393 | 115.6 |
| 2 → 8 → 2, 42 parameters | 0.470% | 0.751% | 0.388 | 115.4 |
| 2 → 24 → 2, 122 parameters | 0.472% | 0.754% | 0.388 | 116.2 |

The solver gained little over simple damped prediction. [Model results](model_results/models.json) include errors at every pose against a 24-step solution with maximum fixed-point residual under 0.000002. The [benchmark](model_bench.py) alternates execution order over two timed loops per method after validation.

### Camera algorithm

The [CUDA camera](adaptive.cu) assigns one warp per pixel. A conservative center-ray test expands sphere bounds to cover subpixel rays for this fixed eye and room. Rays outside these bounds can skip conductor intersections. Reflective regions get extra samples. At uniform 128 spp, the old and new implementations differed by at most one 8-bit level in the 15 poses checked. Accumulation order changes and linear floating-point results are not bit identical.

| Separate paired camera run | Mean ms | FPS | Mean image RMSE |
|---|---:|---:|---:|
| Original, 128 | 7.04 | 142.0 | 2.078 |
| Small network, 128 | 6.92 | 144.5 | 2.081 |
| Small network, 32 / 128 | 5.63 | 177.7 | 2.117 |
| Small network, 32 / 256 | 6.06 | 165.0 | 1.471 |
| Small network, 64 / 256 | 6.33 | 158.0 | 1.431 |

The default gained 16.2% in throughput and reduced mean image RMSE by 29.2%. The smaller network alone had nearly unchanged image error. The larger improvement came from the camera algorithm. Scores are mean per-frame 8-bit RGB RMSE over 15 poses against 4,096 independent camera samples (Sobol seed 5007) and the converged same-grid lighting solution. This measures neither absolute physical bias nor generalization. [Original](model_results/view_original.png) · [Refined](model_results/view_adaptive.png) · [Reference](model_results/target4096.png) · [Measurements](model_results/camera.json).

**Timing and viewer.** Both runs used the RTX Spark N1X, the same 72 × 72 wall grid and 1,024 cached rays per patch as 009. Synchronized times include geometry updates, lighting, camera rendering, tone mapping and host transfer. Window display and initialization are excluded. Compare within each run because system load varied. The live app uses a separate CUDA thread, one outstanding frame and wall-clock motion with 240 pose ticks per second. The Windows viewer reported about 130 FPS in a spot check. It measures draws to the window, independent of physical monitor refresh. Verified pause, resume, full and selective updates and both algorithms. All 17 tests passed.

**Reproduction.** Run the local Python on [motion_model.py](motion_model.py), [model_bench.py](model_bench.py), [adaptive_bench.py](adaptive_bench.py) and then `-m unittest -v`. The undamped pilot used a blend of 1.0 before the damping sweep. [Launch the viewer](Launch%20NePT.cmd).

## 2026-12-26 · 011 · Temporal reconstruction at 768 × 768

**Decision.** Default the [viewer](live.py) to 768 × 768 Temporal with selective path updates. Press A once to see Adaptive at the same resolution. The next two positions restore the 384 × 384 modes from 010. The target was cleaner moving reflections with a mean under 16.67 ms. [Run archive](runs/2026-12-26-011/) · [Measurements](reconstruction_results/run.json) · [Baseline](reconstruction_results/adaptive_25.png) · [Temporal](reconstruction_results/temporal_25.png) · [Reference](reconstruction_results/ref_25.png).

### Implementation and training

- Kept the four moving conductors, moving lamp, 72 × 72 wall grid, 1,024 links per patch, learned diffuse update and selective path index from 010. All comparisons render 768 × 768 natively. The [shared camera sampler](adaptive.cu) uses a different scramble each frame on reconstructed surfaces.
- The [sampling network](reconstruct.py) predicts 32-sample RGB error from roughness, view cosine, reflected vertical direction and alignment with the lamp. A 4 → 8 → 1 ReLU network has 49 parameters. Training uses the same Cornell scene at poses 0, 4, 8, 12 and 16 with six 32-sample scrambles per pose against an independent 2,048-sample image. Pose 20 is validation. Seed 411, 1,200 Adam updates, learning rate 0.015 and 4,096 examples per batch. Validation mean absolute error was 7.18 levels versus 9.49 for a constant median. [Training record](reconstruction_results/training.json).
- The [CUDA planner](reconstruct.cu) assigns 32, 64, 96 or 128 samples to rough interiors and adds 32 when motion exceeds two pixels or the material changes at the pixel. Diffuse surfaces use 32 samples, sharp mirrors use 128 and potential metal boundaries use 256. A same-object 5 × 5 Gaussian filter smooths rough interiors. Each current hit is mapped back to the previous sphere position and projected into the old image. Require matching object IDs on all four bilinear taps. Discard history for large motion or lamp jumps and reduce its contribution for color changes and motion. Mirror reflections, diffuse shadows and silhouettes are evaluated fresh. This approximation tracks the primary surface and can lag changing secondary reflections.

### Results

| Camera method | Mean ms | FPS | Within 16.67 ms | Image RMSE | Rough metal RMSE | Frame change RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive baseline | 12.82 | 78.0 | 259/288 | 1.416 | 4.990 | 4.437 |
| Reduced samples alone | 10.42 | 96.0 | 282/288 | 2.334 | 8.872 | 12.406 |
| Spatial filter only | 10.22 | 97.9 | 286/288 | 0.989 | 2.709 | 3.678 |
| Both filters, fixed 80 plus motion boost | 10.41 | 96.0 | 284/288 | 0.981 | 2.662 | 2.215 |
| Both filters, learned allocation without motion boost | 10.12 | 98.8 | 283/288 | 0.980 | 2.653 | 2.210 |
| Both filters, learned allocation with motion boost | 10.49 | 95.3 | 285/288 | 0.973 | 2.609 | 2.109 |

The final variant gained 22.2% FPS and reduced overall image error 31.3% and rough metal error 47.7%. Spatial filtering delivered most of the single-frame improvement. Temporal reuse reduced frame change error 42.7% relative to spatial filtering alone. With similar average sampling (43.24 vs 43.34 samples per pixel), learned allocation reduced whole-frame error by only 0.9% versus the fixed control. The motion boost cost 0.37 ms relative to the unboosted temporal variant and lowered frame change error by 4.6%. Retained it for the live demo.

**Protocol and limits.** The [benchmark](reconstruction_bench.py) rotates the six methods over two 144-frame loops on the RTX Spark N1X. Each timed frame includes motion, cache updates, lighting, rendering, display transform and host transfer. Excludes graph setup and window display. Temporal p95 was 14.84 ms versus 18.79 ms for Adaptive. The [earlier pilot](reconstruction_results/initial.json) without a motion boost ran faster in absolute terms. Compare within each run. Window tests showed 77–93 FPS in short selective Temporal readings. Monitor refresh and sustained performance were not measured.

Compared 17 poses after training with a 24-step same-grid diffuse solution and 4,096 independent camera samples per pixel (Sobol seed 5007). Errors average 8-bit RGB RMSE across poses. Frame change measures error in the difference between consecutive frames on current rough interiors for nine adjacent pairs. It includes motion and sampling noise. Mean error on newly exposed background was 0.762 for all six methods. Reuse was zero outside rough interiors. Neither observation rules out every possible ghosting artifact. These are same-scene results with a fixed eye. No moving camera or unseen material set was tested.

**Reproduction.** Use the local Python to run `reconstruct.py`, then `reconstruction_bench.py` and `-m unittest -v`. All 20 tests passed, including [history reset, motion, exposure changes and packed network checks](test_reconstruction.py). Verified pause and resume, full and selective updates, and cycling through all four viewer modes.

## 2026-12-26 · 012 · Sampling network shapes and higher frame rates

**Decision.** The viewer starts in Fast mode at 768 × 768. Use A once to return to Temporal, the 011 baseline. Fast uses a 4 → 12 → 6 → 1 ReLU network with 145 parameters, including biases. The original 867-parameter initial solver and 42-parameter motion model still run during setup. Fast uses 1,054 trained parameters in total. Only the 145-parameter policy runs per eligible pixel each frame.

**Result.** On the second motion test Fast increased mean renderer throughput by 11.8%, reduced mean whole-image error by 0.37% and reduced frame change error on rough surfaces by 2.41%. Most of the speed came from reusing camera calculations. The network alone improved quality slightly and changed throughput by only 0.15%. [Snapshot](runs/2026-12-26-012/) · [Confirmation data](shape_results/confirm.json) · [Temporal](shape_results/confirm_current.png) · [Fast](shape_results/confirm_original_inputs.png) · [Reference](shape_results/confirm_ref.png).

### Search and screening

1. [Training](shape_train.py) covered 46 layer configurations with each of two feature sets. Included a linear map and one through four hidden layers, widths 1–64, widening, narrowing and bottleneck variants. The 92 models range from 5 to 3,201 parameters. The additional inputs are products, squares and a thresholded highlight alignment derived from the original four features. This finite search covers compact per-pixel ReLU networks. It does not establish an optimum across arbitrary architectures. The setup-only networks were held fixed because their inference is outside the frame loop.
2. Reused 011's training and validation split. Each fit used seed 411 and 1,200 fused Adam steps, learning rate 0.015, batches of 4,096 and smooth L1 loss with beta 3. The best validation MAE for predicting noise was 3.96 for 8 → 64 → 32 → 16 → 1. Prediction accuracy alone was a poor guide to final rendering performance. [Fit metrics](shape_results/fit.json) · [Packed weights](shape_results/weights.pt).
3. [Screening](shape_screen.py) replayed the same four camera sample tiers and motion boosts at 24 poses in three eight-frame segments beginning at 27, 52 and 101. The last three frames in each segment used independent 4,096-sample references with seed 4991. Each architecture used eight score multipliers between 0.55 and 1.8 before applying the sample thresholds. Of 736 combinations, 419 matched or beat both baseline rough-surface RGB RMSE and frame change error on common rough interiors. The lowest qualifying rough-surface budget was 81.69 samples versus 86.75. Screening reuses ray prefixes and measures quality, not FPS. [All policies](shape_results/screen.json).
4. [End-to-end benchmark](shape_bench.py) used specialized CUDA implementations with interleaved render order over two full cycles. No window, setup or reference time is included. All arms shared 011's motion, geometry, resolution, lighting solve and reference protocol. Diffuse lighting tensors matched exactly. The first comparison used 288 frames per method, the same 17 quality poses as 011 and nine consecutive pairs. The second used 576 frames per method, half the movement between frames, 16 separate quality poses and eight consecutive pairs against an independent 4,096-sample reference with Sobol seed 7921. The first pose in each new pair falls halfway between whole-number poses. Both tests use the same room.

### Paired renderer results

| Second test | FPS | Mean ms | p95 ms | Image RMSE | Rough RMSE | Frame change RMSE |
|---|---:|---:|---:|---:|---:|---:|
| Temporal 4 → 8 → 1 | 98.67 | 10.14 | 12.92 | 0.8676 | 2.2470 | 1.6768 |
| New network only | 98.82 | 10.12 | 12.52 | 0.8644 | 2.2272 | 1.6365 |
| Camera cache only | 110.55 | 9.05 | 11.49 | 0.8676 | 2.2470 | 1.6768 |
| 8 → 16 → 1 and cache | 110.61 | 9.04 | 11.51 | 0.8671 | 2.2442 | 1.6677 |
| 8 → 8 → 4 → 1 and cache | 110.10 | 9.08 | 11.52 | 0.8655 | 2.2343 | 1.6497 |
| Fast 4 → 12 → 6 → 1 and cache | 110.33 | 9.06 | 11.32 | 0.8644 | 2.2272 | 1.6365 |

The 8 → 16 → 1 policy led Fast by 0.28 FPS in the second test. Selected Fast for lower image and motion errors in both tests. Both Fast and Temporal met the 16.67 ms deadline in 572 of 576 frames in the second test. Fast was quicker on average in 23 of 24 consecutive 24-frame blocks. The [first test](shape_results/finalists.json) gave 111.25 → 125.84 FPS and 0.9725 → 0.9674 image RMSE. Its no-sampling-network control used 80 rough samples plus the motion boost and the same cache. It achieved 123.67 FPS with 0.9813 image RMSE and 2.2154 frame change error. The 3,201-parameter predictor reached 124.26 FPS with 0.9707 image RMSE. Small timing differences vary with load.

### Why the speed changed

The [camera cache](static_camera.cu) precomputes the 32 primary samples for static diffuse surfaces. It combines albedo and bilinear interpolation weights for up to eight patch indices and reads current lighting on every frame. Potential metal hits, the emitter strip on the ceiling and pixels requiring more taps are traced normally. About 79.4% of pixels reused these fixed calculations. Caching alone changed checked output by at most one 8-bit level due to floating-point operation order. Allocation is 74.25 MiB at 768 × 768. Recreate it if the camera, diffuse geometry, textures, light travel strip or primary samples change.

In a separate instrumented loop, the old planning kernel including network inference averaged only 0.054 ms. Planning plus cached lighting now took 0.316 ms while camera sampling fell from 4.18 to 2.48 ms. These are kernel diagnostics from [CUDA events](shape_results/profile.json), separate from synchronized end-to-end throughput. [CUDA specialization](shape_runtime.py) · [Tests](test_shapes.py).

**Reproduction.** Run the local Python on `shape_train.py`, `shape_screen.py` and `shape_bench.py --methods current cache_only fixed network_only single lean compact balanced original_inputs wide`. For confirmation use `shape_bench.py --label confirm --methods current cache_only single deep_only original_inputs balanced --substeps 2 --cycles 2`, then `shape_profile.py` and `-m unittest -v`. All 22 tests passed. The viewer worker returned valid RGB frames when cycling all five modes and switching between full and selective updates.

## 2026-12-26 · 013 · Can NePT sustain 60 FPS at native 1080p?

**Decision.** Start the viewer in HD for full quality. Press A once for HD Lite when consistent frame times matter. Both modes render 1920 × 1080 natively, 3.52 times the pixels of the 768 × 768 mode. Full quality exceeded 60 FPS in the renderer benchmark but averaged 56.9 FPS in the live window. Lite averaged 83.5 FPS in the window. [Run archive](runs/2026-12-26-013/) · [Full quality](hd_results/full.png) · [Lite](hd_results/lite.png) · [Reference](hd_results/reference.png).

| Window at 1:1 scale | Average FPS | Mean ms | p95 ms | Frames within 16.67 ms |
|---|---:|---:|---:|---:|
| [HD](hd_results/live.json) | 56.94 | 17.56 | 20.89 | 216/600 |
| [HD Lite](hd_results/live_lite.json) | 83.46 | 11.98 | 13.84 | 599/600 |

The [window test](hd_live.py) measures 600 consecutive draw intervals after 60 warm-up frames per setting with selective updates and wall-clock motion. It counts completed calls to the Windows drawing API. It does not measure physical screen refresh. The first viewer run averaged 58.27 FPS with the 1920 × 1080 frame scaled to 1895 × 1066. The viewer now measures the actual toolbar height and allocates the full image area on a sufficiently large desktop. The table shows native-size draws.

| Paired renderer test | Average FPS | Mean ms | p95 ms | Frames within 16.67 ms | Image RMSE |
|---|---:|---:|---:|---:|---:|
| Original Fast at 1080p | 53.21 | 18.79 | 20.67 | 0/576 | 0.870 |
| HD | 73.35 | 13.63 | 15.19 | 572/576 | 0.870 |
| HD Lite | 96.04 | 10.41 | 11.70 | 575/576 | 1.086 |

**Method.** The [paired test](hd_compare.py) interleaves all three modes on the RTX Spark N1X with the same 288-pose moving scene. After one warm-up and verification loop, rotate the order per frame and reverse it on the second timed loop. Include path updates, lighting, rendering, tone mapping and transfer to CPU memory. Exclude setup, reference renders and window drawing. Timing varies with load. The [initial unoptimized run](hd_results/native.json) averaged 37.50 FPS and the first [queued run](hd_results/queue_0.json) averaged 63.98 FPS. Use the [paired results](hd_results/paired.json) for comparisons.

**Rendering.** Preserved the 4 → 12 → 6 → 1 policy, selective updates, 72 × 72 wall grid and 1,024 links per diffuse patch. The 16:9 camera uses a wider field of view with a lower eye to keep all moving spheres in frame. The lamp is above the crop and still contributes illumination. Projection, history reprojection, neighborhood bounds, static camera weights and pixel padding use the new dimensions. The original square camera remains available.

About 84% of pixels could reuse diffuse camera weights in two spot checks. The [CUDA work queue](hd_camera.cu) schedules rays for the remaining pixels. It preserves each pixel's sample order, fuses display conversion into one kernel and uses two pinned host buffers. A returned HD frame must be copied if retained across two more renders. Windows receives BGR data directly. HD keeps the original 32–256 sample policy. Lite uses 128 samples at boundaries, 32 or 64 on rough metals and 64 on the mirror. Fresh rays per image pixel averaged 18.92 in HD and 9.79 in Lite, including cached pixels with zero new camera rays.

**Quality.** On eight poses, all three methods had identical diffuse lighting tensors and material tags. HD and original Fast matched sample allocations, with at most one 8-bit level of difference in checked images. Against independent Sobol seed 8855, 2,048 samples near metals, 256 elsewhere and a 24-step same-grid solve, Lite had 24.9% higher whole-frame RGB RMSE and 19.2% higher rough metal RMSE. The current comparison covers this room and motion path only.

**Reproduction.** Run the local Python on `hd_bench.py`, `hd_compare.py`, `hd_live.py` and `-m unittest -v`. Keep the viewer visible and unpaused while it measures both modes. All 24 tests passed, including rectangular projection, queue coverage, cached versus uncached images and RGB/BGR ordering.

## 2026-12-26 · 014 · Do the trained networks generalize to an orbital bay?

**Result.** The original HD networks worked without retraining. Removing all three gave essentially the same image error and similar throughput. In the [native window](orbital_results/live.json), HD averaged **55.27 FPS** over 600 draw intervals after 60 warm-up frames. Median draw time was 14.91 ms and p95 was 36.01 ms. Only 388/600 draws met the 16.67 ms target. This measures Windows draw calls at 1920 × 1080, excluding physical display refresh.

[Run archive](runs/2026-12-26-014/) · [Frozen HD](orbital_results/bay_144.png) · [No nets](orbital_results/plain_144.png) · [Reference](orbital_results/bay_reference_144.png) · [7× absolute error](orbital_results/diff.png) · [Panels follow-up](orbital_results/panels_144.png)

**What changed.** The [orbital bay](orbital.py) replaces the Cornell scene with catwalks, gantries, three moving oblate metal ships, a mirror canopy, painted hulls, static amber and cyan emitters, a moving overhead source and an emissive planet and starfield backdrop. The [CUDA scene](orbital.cu) uses a new camera, surface optics and trajectories. Rebuilt the camera cache, transport links and motion bounds for the bay. Kept the original lighting correction, motion and sampling networks frozen. Verified SHA-256 hashes of all three checkpoints before and after evaluation. Both scenes still use an enclosed volume, grid-aligned diffuse geometry, analytic moving objects and a fixed camera. Transfer to arbitrary meshes and moving viewpoints remains untested.

| 1080p renderer | FPS | p95 ms | Within 16.67 ms | RGB RMSE | Rough metal RMSE | Mean diffuse error |
|---|---:|---:|---:|---:|---:|---:|
| Cornell HD | 59.53 | 22.02 | 341/576 | 0.883 | 2.395 | 0.319% |
| Orbital HD | 74.58 | 17.39 | 538/576 | 2.797 | 14.397 | 0.156% |
| Orbital Fixed rays | 72.76 | 17.33 | 536/576 | 2.795 | 14.388 | 0.156% |
| Orbital No nets | 73.04 | 16.81 | 545/576 | 2.795 | 14.388 | 0.162% |
| Orbital HD Lite | 94.53 | 13.41 | 568/576 | 2.881 | 14.543 | 0.156% |

**Controls.** The [paired benchmark](orbital_bench.py) rotates the order of five configurations and reverses it on the second pass on the RTX Spark N1X. After 288 warm-up poses, each mode renders 576 timed frames including lighting, tone mapping and CPU transfer, excluding setup, references and window drawing. Fixed rays uses 80 samples on rough metal plus the same 32-sample motion boost. No nets also uses six uniform initial iterations and a damped linear predictor with coefficients (1, 0, 0.8). Both retain selective updates, camera caching and filtering. The bay required 6.26 fresh rays per pixel versus 18.84 in Cornell HD, largely because reflective objects covered fewer pixels. The speed difference between scenes cannot be attributed to learning.

**Quality.** The [measurements](orbital_results/run.json) cover 15 poses including seven adjacent pairs. RGB RMSE uses 8-bit display values. Diffuse error is the relative L2 norm against a converged fixed-point solve on the same 72 × 72 wall grid, with 36,736 bay patches and 1,024 links each. Bay transport and camera Sobol seeds were 9201 and 9202. The reference used independent camera seed 20065 with 2,048 samples near metal and 256 elsewhere. Selectively updated destinations and weights matched full traversal exactly at all checked poses. At most four of 37,617,664 links encountered the missing-patch fallback during a full traversal.

The neural solver reduced mean diffuse error by about 4% relative to No nets. Peak diffuse error was 0.209% with the networks. The small gain did not translate to lower final RGB error. On frames 50, 144 and 238 a [second reference](orbital_results/independent_144.png) used 4,096 independent links per patch with seed 10213. Both methods averaged 3.31 RMSE against it. The references differed by about 1.76 RMSE, so the matched-cache metric misses appreciable sampling error.

**Separate follow-up.** The original filter smeared painted seams. After inspecting the test images, added material labels to restrict spatial and temporal filtering to matching hull panels. In the [three-pose comparison](orbital_results/panels.json), mean RGB RMSE was 2.522 before filtering, 2.812 with the original filter and **1.748 with Panels**, a 38% reduction from the original. Rough metal RMSE fell from 14.35 to 7.61. The raw colors and ray allocations matched exactly. A separate paired 288-frame run measured 61.42 FPS original and 61.69 FPS Panels. Compare within that run because load varied. Panels is a scene-aware adjustment made after the transfer test. Evaluate it on unseen materials before making it the default.

**Reproduction.** Run these from the project folder with the viewer closed for renderer timing. Keep the live window visible and unpaused during measurement. All [26 tests](orbital_results/tests.log) passed. Verified all five viewer modes with selective updates and full rebuilds.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m unittest -v
& $py orbital_bench.py
& $py panel_check.py
& $py hd_live.py --orbital
```

## 2026-12-26 · 015 · Can a network predict lighting on patches we skip?

**Result.** Refreshing 25% of diffuse patches per frame raised renderer throughput from 69.90 to 95.43 FPS (+36.5%). Mean final image error increased 0.97%, while diffuse lighting error increased from 0.161% to 0.771%. Using a fixed blend at the same budget reached 96.40 FPS. The learned blend lowered mean lighting error 9.7% and peak error 20.0% against that control. Most of the speedup came from scheduling fewer updates. Keep HD as the default and make the comparison available in [Launch Predict](Launch%20Predict.cmd).

[Archive](runs/2026-12-26-015/) · [1080p data](predict_results/renderer.json) · [Isolated lighting](predict_results/lighting.json) · [Original HD](orbital_results/bay_144.png) · [Neural 25%](predict_results/neural4_144.png) · [Fixed 25%](predict_results/fixed4_144.png) · [32× absolute difference from HD](predict_results/delta_144.png) · [Reference](orbital_results/bay_reference_144.png)

| Patches refreshed | Renderer FPS | p95 ms | Within 16.67 ms | Lighting ms | Diffuse error | RGB RMSE | Frame change RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original HD · 100% | 69.90 | 18.44 | 494/576 | 5.83 | 0.161% | 2.816 | 2.330 |
| Fixed · 50% | 85.59 | 14.89 | 567/576 | 3.60 | 0.493% | 2.828 | 2.358 |
| Neural · 50% | 85.34 | 15.55 | 562/576 | 3.58 | 0.462% | 2.826 | 2.354 |
| Fixed · 25% | 96.40 | 13.02 | 573/576 | 2.01 | 0.854% | 2.849 | 2.372 |
| Neural · 25% | 95.43 | 13.62 | 570/576 | 2.13 | 0.771% | 2.843 | 2.368 |

**Algorithm.** The [solver](predict_solver.py) cycles through a checkerboard or the four positions in each 2 × 2 group. For each active patch the [CUDA kernels](predict.cu) refresh potentially affected paths against the pose at its last measurement, then gather 1,024 links with current emission and the previous frame's reflected light. For the remaining patches, estimate incident light from the last physical observation plus its age times a blend of two slopes. The first slope measures change over the patch's last refresh interval. The second averages changes on nearby freshly measured patches on the same surface. Mirror the neighborhood at 8 × 8 block edges. Store observations separately from predictions so each patch gets a physical correction within two or four frames. Selection is periodic. The model cannot request an early refresh on a difficult patch.

**Training.** [Teacher generation](predict_data.py) uses 289 Cornell poses, Sobol seed 123, with 12 warm-start iterations per pose. Relative L2 error at the 13 convergence checks stayed below 0.001%. The [314-parameter MLP](predict_train.py) shares weights across RGB channels and patches. Its 9 → 16 → 8 → 2 layers use ReLU hidden activations and two sigmoid outputs. Inputs include slope magnitudes, disagreement, neighborhood spread, previous lighting, reflectance, distance to moving bounds, age and lamp direction changes. Trained with seed 361, AdamW, 1,600 batches of 16,384 withheld channel values alternating between the two schedules, and smooth L1 loss on normalized changes. Training used converged history. At inference the estimates feed back through the next gather. [Training log](predict_results/training.json) · [Checkpoint](predict_results/predict.pt).

**Control.** The [benchmark](predict_bench.py) holds the orbital bay out of training for the new model. All modes share six-step HD initialization and the original camera network. The two fixed controls replace only the new predictor with 0.5 times the patch slope plus 0.25 times the local mean slope. These are hand-selected weights. Both reduced-budget methods replace HD's full-patch motion update. Original HD, half and quarter schedules retraced 5.133, 2.582 and 1.306 million diffuse links per frame on average. The 74.55% reduction applies only to the diffuse ray retraces. The 1080p camera budgets matched exactly on the checked frames.

**Measurements.** RTX Spark N1X, 36,736 diffuse patches. After 288 warm-up frames each mode rendered 576 timed frames interleaved with a rotating order reversed in the second cycle. Synchronized timings include tone mapping and host transfer. A separate run replaced the camera with a single-pixel readback to isolate lighting. Timings vary with load. The viewer closed during the live comparison after the first HD block, so no paired on-screen FPS result is available. The viewer worker was verified in all five modes forward and backward. [All 27 tests passed](predict_results/tests.log), including CUDA versus PyTorch prediction and scheduled links versus full traversal.

**Quality limits.** Compared 31 poses including lamp reversals and 22 adjacent pairs against the converged same-grid reference with independent Sobol camera seed 20065, 256 samples on flat surfaces and 2,048 near metals. Error in the table is relative L2 for patch lighting and 8-bit RMSE for RGB and whole-image frame differences. Neural 25% reduced patch error on 22/31 poses versus Fixed 25%. Final RGB error improved only 0.22% against Fixed 25%. The large shared reflection error can hide lighting differences. The direct difference between Neural 25% and HD averaged 0.429 RGB levels RMS. This test covers one trajectory with a fixed viewpoint. Abrupt geometry or light changes can leave up to three frames of stale lighting. A useful next check is to spend extra updates on patches with high predicted error.

**Reproduction.** From the project folder, run the following with other GPU viewers paused. The optional window timing run closes on completion.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py predict_data.py
& $py predict_train.py
& $py -m unittest -v
& $py predict_bench.py
& $py predict_live.py --measure
```

## 2026-12-26 · 016 · How much do we gain by predicting 90% of diffuse patches?

**Result.** Increasing prediction from 75% to 90% raised 1080p renderer throughput from 99.75 to 108.33 FPS (+8.6%) on the orbital bay. Frame time fell by 0.79 ms. Mean image RMSE rose 1.4%, frame-change RMSE rose 1.1%, and the longer test showed increased lighting error on the underlying surfaces. Keep 75% for better lighting accuracy when targeting 60 FPS. Use 90% when the extra headroom matters. These are renderer timings including host transfer. The live window was not timed.

[Archive](runs/2026-12-26-016/) · [Renderer data](predict90_results/renderer.json) · [Isolated lighting](predict90_results/lighting.json) · [All poses](predict90_results/cycle.json) · [75%](predict_results/neural4_144.png) · [90%](predict90_results/neural10_144.png) · [32× absolute difference](predict90_results/delta_144.png) · [Reference](orbital_results/bay_reference_144.png)

| Predicted | Renderer FPS | p95 ms | Within 16.67 ms | Lighting ms | RGB RMSE | Frame change RMSE | Diffuse error on 31 poses |
|---|---:|---:|---:|---:|---:|---:|---:|
| HD · 0% skipped | 73.17 | 16.77 | 546/576 | 4.794 | 2.816 | 2.330 | 0.161% |
| 75% · original weights | 99.75 | 11.97 | 572/576 | 1.311 | 2.843 | 2.368 | 0.771% |
| 90% · fixed blend | 108.75 | 10.85 | 574/576 | 0.646 | 2.897 | 2.384 | 1.425% |
| 90% · original weights | 108.50 | 10.97 | 574/576 | 0.682 | 2.887 | 2.381 | 1.335% |
| 90% · trained for ten frames | 108.33 | 11.14 | 576/576 | 0.670 | 2.883 | 2.393 | 1.269% |

**Schedule.** The [ten-phase stencil](predict_train.py) splits each 8 × 8 parent using (3u + v) mod 10 and rotates the larger groups between parents. Six phases contain 3,674 patches and four contain 3,673. Each of 36,736 patches gets exactly one 1,024-link gather per ten rendered frames. The [link update](selective_tile.cu) and [gather](predict.cu) both skip padding. Skipped patches use the four nearest measured neighbors in the same parent. Per-phase poses preserve the selective invalidation test over longer intervals. Predictions can be up to nine frames old. On the 31 checked poses, relative L2 error averaged 0.054% for just-measured patches and 1.767% for patches last measured nine frames ago.

**Training and controls.** Evaluated the original 314-parameter predictor unchanged, the same architecture trained from scratch on ten-frame intervals, and the existing fixed slope blend. Used the Cornell teacher, seed 361, 1,600 batches of 16,384 samples and loss from experiment 015. The orbital bay stayed out of training. The [checkpoint](predict90_results/predict.pt) and [training log](predict90_results/training.json) are separate from the original run. All three 90% methods retraced identical counts of candidate links, averaging 540,058 per frame versus 1,306,284 at 75% and 5,132,628 in HD. This saves 58.7% of the remaining diffuse retraces versus 75%. Camera sample budgets matched exactly on checked poses.

**Method.** Repeated the experiment 015 [paired benchmark](predict_bench.py) on RTX Spark N1X with all five configurations in this run. One warm-up loop of 288 poses and two interleaved timed loops with reversed order on the second. The trained 90% model was faster than 75% in all 24 consecutive blocks of 24 timed frames. A separate lighting-only pass includes one-pixel readback. Full images were checked at 31 poses including 22 adjacent pairs against a converged same-grid solve with independent camera seed 20065 and 256–2,048 samples. The shared HD camera and reflection errors can hide larger differences in diffuse lighting. The trained 90% version gave the lowest single-image error among 90% modes, with slightly higher frame-change error than both controls.

**Longer check.** The trajectory repeats after 288 frames and the refresh phase after ten. The [joint cycle test](predict_cycle.py) warms up for 288 frames and evaluates the next 1,440 without resetting, covering every pose at every phase it reaches. Against converged references, mean / maximum diffuse errors were 0.778% / 0.889% for 75%, 1.563% / 2.387% for fixed 90%, 1.424% / 1.707% for frozen 90% and 1.317% / 1.552% for retrained 90%. Retraining reduced mean error by 7.5% versus the original network at 90%. Against fixed 90%, it reduced mean error by 15.7% and peak error by 35.0% at similar speed. Mean error stayed within 1.314–1.320% across the five laps. Large abrupt changes and other scenes remain untested.

**Reproduction.** [All 27 tests passed](predict90_results/tests.log), including phase coverage, padding, full-traversal comparisons and CUDA inference parity. Exercised all eight viewer modes with 1080p frames, then returned to Neural 90% and HD. The [viewer](Launch%20Predict.cmd) now labels fractions predicted. Press **A** once from HD for 90% and again for 75%. The original experiment 015 archive preserves its old refresh labels and window timing order.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py predict_data.py
& $py predict_train.py --ten
& $py -m unittest -v
& $py predict_bench.py --ten
& $py predict_cycle.py
```

## 2026-12-26 · 017 · Can we predict reflected camera samples?

**Decision.** Use Half · Bay for a balance of quality and speed on the orbital scene. It reached 213.73 FPS versus 119.95 FPS for the previous camera in the same run, with 66.3% fewer fresh camera samples. Quarter · Bay reached 242.50 FPS. Keep the mirror sampled every frame. Also skipping half the mirror pixels gained only 2.6% throughput while mirror error rose from 3.95 to 16.20. The main speed gain came from reducing sample counts. The trained blend improved reconstruction at essentially the same speed as a fixed filter.

[Archive](runs/2026-12-26-017/) · [Initial transfer test](ray_results/run.json) · [Follow-up benchmark](ray_results/local/run.json) · [Previous camera](predict90_results/neural10_144.png) · [Half](ray_results/local/half_local_144.png) · [Quarter](ray_results/local/guard_local_144.png) · [Quarter + mirror](ray_results/local/quarter_local_144.png) · [Reference](orbital_results/bay_reference_144.png)

| Follow-up at native 1080p | Renderer FPS | p95 ms | Camera rays M/frame | RGB RMSE | Rough RMSE | Mirror RMSE | Frame change RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous HD | 119.95 | 10.05 | 13.090 | 2.883 | 14.370 | 2.071 | 2.393 |
| Panels HD | 119.20 | 10.17 | 13.090 | 1.871 | 7.743 | 2.071 | 1.758 |
| Panels Lite | 173.75 | 6.82 | 6.887 | 2.029 | 8.241 | 2.868 | 1.984 |
| Half · Bay | 213.73 | 5.54 | 4.410 | 2.101 | 8.225 | 3.947 | 2.153 |
| Half · Cornell, mirror protected | 214.68 | 5.52 | 4.410 | 2.176 | 8.779 | 4.053 | 2.169 |
| Half · Fixed | 214.71 | 5.42 | 4.410 | 2.205 | 8.999 | 4.053 | 2.255 |
| Quarter · Bay | 242.50 | 4.81 | 3.345 | 2.422 | 10.568 | 3.947 | 2.615 |
| Quarter · Cornell, mirror protected | 240.54 | 4.97 | 3.345 | 2.465 | 10.861 | 4.053 | 2.638 |
| Quarter · Fixed | 239.90 | 4.86 | 3.345 | 2.595 | 11.749 | 4.053 | 2.931 |
| Quarter + mirror · Bay | 248.74 | 4.74 | 3.008 | 2.892 | 10.568 | 16.195 | 3.437 |
| Quarter + mirror · Fixed | 247.10 | 4.83 | 3.008 | 3.038 | 11.749 | 16.198 | 3.696 |

**What is predicted.** All modes retain experiment 016's ten-phase diffuse solver, fixed camera, static diffuse footprints and analytic visibility checks. The [camera](ray_predict.py) reconstructs the color that primary camera samples and their reflected paths would contribute. It does not infer intersection distances or the individual ray directions. Ray totals count new camera samples, excluding center tests, secondary bounces, cached background taps and diffuse lighting updates.

**Sampling.** The [GPU scheduler](ray_predict.cu) rotates a checkerboard in Half and a 2 × 2 pattern in Quarter. A metal pixel with no same-panel sample in its immediate neighborhood gets its own rays. Measured rough pixels use 64 rays, mirror pixels 32, silhouettes 96 and uncached diffuse pixels 32. The former HD camera spent up to 256 rays at silhouettes and 128 on mirrors. Half skipped 49.82% of rough interiors and Quarter skipped 74.32%. Quarter + mirror also skipped 50.00% of mirror interiors. All sparse arms use paint labels from experiment 014. Panels HD isolates those labels with the original ray budget. Against Panels HD, Half · Bay was 79.3% faster with 12.3% higher RGB error and 22.5% higher frame-change error. The corresponding comparison against previous HD was 78.2% faster with 27.1% lower RGB error and 10.0% lower frame-change error. Avoid crediting the entire improvement to learning.

**Network.** A 380-parameter 12 → 16 → 8 → 4 ReLU network uses softmax weights to blend a fresh measurement, a 3 × 3 local estimate, a 5 × 5 weighted estimate and validated history. A skipped center uses the local estimate. Invalid history uses the spatial estimate. Mirror pixels never use history. Inputs include measurement and mirror flags, estimated sampling error, motion, history validity, luminance, candidate disagreement, local variation and spatial support. The fixed control uses the same samples and panel constraints with HD's temporal rule and a local fallback for missing mirror pixels. The [training loss](ray_train.py) compares tone-mapped RGB values to independent 1,024-sample targets. Training used seed 1741, AdamW and 1,600 batches of 8,192 samples per model. Training histories used the fixed filter. Evaluation fed each model its own history.

**Original transfer test.** The [Cornell model](ray_results/weights.pt) learned from 1,572,864 observations at 960 × 540 across 32 poses, seed 34102 for the reference camera. On the orbital bay, the unguarded Half model gave 3.102 RGB RMSE versus 2.205 for the fixed rule. It blurred even freshly measured mirror pixels, with 22.33 mirror RMSE versus 4.05. The dense 32-ray control scored 3.105 RGB RMSE at 175.41 FPS compared with Half at 178.99 FPS and 3.102 RMSE. The previous camera reached 97.31 FPS in that first run. Compare timings within each run because load varied.

**Follow-up.** After observing this failure, added a bypass for measured mirrors in the Cornell variants. Independently trained a [Bay model](ray_results/local/weights.pt) from scratch at 1920 × 1080 on [30 distinct orbital poses](ray_results/local/training.json) and 1,966,080 observations with camera seed 34103. Its training targets use the same predicted diffuse field to isolate camera error. None of these poses were among the 31 evaluated, though they share the scene and motion path. The follow-up is a same-scene test and the evaluation cases informed the design. The Bay model can still mix measured mirror samples. Compared with fixed reconstruction on identical samples, the Bay model reduced RGB error by 4.7% at Half and 6.7% at Quarter. Quarter's frame-change error fell by 10.8%. With 96 silhouette samples, edge error rose to 11.77 from HD's 7.20, a remaining limitation.

**Measurement.** The [benchmark](ray_bench.py) ran on RTX Spark N1X with 288 warm-up frames and 576 timed frames per method. Rotated method order each frame and reversed it on the second timed lap. The renderer timer includes tone mapping and host transfer and excludes window drawing. The reference uses a separate fully rebuilt 1,024-link scene, converged patch lighting and independent Sobol seed 20065 with 2,048 samples near metals and 256 elsewhere. Checked identical lighting and camera poses at 31 frames. Checked all-frame ray totals between each learned and fixed pair. RMSE uses displayed 8-bit RGB. Frame-change error compares image differences on 22 adjacent pairs and is a proxy for temporal artifacts. [All 29 tests passed](ray_results/tests.log), including PyTorch vs CUDA inference, stale-buffer checks and mirror protection. The viewer worker returned full 1080p frames in all ten modes.

**Reproduction.** Run in the existing environment with experiment 015's Cornell teacher and both lighting checkpoints in place. The two camera training and benchmark runs write separate checkpoints and reports.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py ray_train.py
& $py ray_bench.py
& $py ray_train.py --local
& $py ray_bench.py --local
& $py -m unittest -v
```

### 017A · Fastest neural setting versus the image reference

The [timing follow-up](ray_results/local/reference_fps.json) compared Quarter + mirror · Bay with the actual high-sample image reference on the same 31 poses at 1080p. After warm-up the neural renderer averaged **127.13 FPS** (7.87 ms), versus **2.92 FPS** (342.82 ms) for full link rebuilding, converged diffuse lighting and 256–2,048 camera samples. This is a 43.6× throughput ratio across different quality budgets. The reference images matched the prior saved outputs exactly at poses 50, 144 and 238. The same-budget fixed camera reconstruction averaged 116.22 FPS and the previous HD camera averaged 56.15 FPS in this run.

The [script](ray_reference_fps.py) rotates the timing order across poses, advancing the interactive modes on every intermediate frame. Timings include host transfer and exclude window drawing. Run the local Python on `ray_reference_fps.py`, then `ray_reference_fps.py --continuous`. The second invocation ran the neural mode alone after a full warm-up lap and averaged 129.27 FPS across 576 frames, with p95 19.60 ms. This is lower than the earlier 248.74 FPS result. The cause of the timing variation was not isolated.

### 017B · What changed between 249 FPS and 127 FPS?

The [original run](ray_results/local/run.json) interleaved eleven modes. The [follow-up](ray_results/local/reference_fps.json) timed 31 selected poses alongside the reference and then ran Quarter + mirror · Bay alone. The paired test reached 127.13 FPS and the separate 576-frame test reached 129.27 FPS. The original 576 frames had a median of 3.96 ms and zero frames above 10 ms. The slower continuous run had a median of 4.32 ms but 156 frames above 10 ms, which accounted for 92.5% of the added wall time compared with the corresponding original frames. This also occurred without the reference running. Source hashes in archive 017 and the model checkpoint hashes matched.

In a [fresh diagnostic](ray_results/local/timing_diagnostic.json), a 288-frame warm-up was followed by four consecutive 288-frame laps. The ordinary synchronized renderer reached 277.29 FPS and 272.12 FPS on the first and last measured laps. The middle laps used CUDA events around pose updates and graph execution with pinned asynchronous readback (266.39 FPS) and with no readback (273.86 FPS). No measured frame exceeded 10 ms. The stalls disappeared before GPU event timing was available, so there is no evidence isolating their source. Future tests should capture device timing and system load during slow and fast periods. Do not combine the fastest throughput here with a separately timed reference to claim a neural speedup.

## 2026-12-26 · 018 · Can a network move each patch, with exact math choosing the step?

**Decision.** Do not use the network. In the divided doorway it lowered error by 9 to 24% against exact-3 at equal gathers, which is about break-even once its own cost is included. Keep the solver loop and replace the network with a coarse solve on wall cells. That version uses one full gather per frame. It had lower doorway error than exact-3 with four gathers and ran at 3.6 times its measured frame rate. The live renderer was not changed.

[Full write-up](patch_solver/README.md) · [Doorway frames](patch_solver/results/doorway_10138_72.png) · [Measurements](patch_solver/results/)

| Doorway, rear lamp, 72 grid | Full gathers | Mean error | Error at lamp jump | GPU median ms | GPU p95 ms | FPS |
|---|---:|---:|---:|---:|---:|---:|
| exact-3 | 3 | 0.239% | 15.6% | 21.24 | 43.10 | 40.1 |
| exact-3 | 4 | 0.106% | 7.2% | 28.36 | 56.68 | 33.1 |
| Per-patch network | 3 | 0.181% | 14.0% | 23.19 | 52.26 | 37.9 |
| Per-patch network | 4 | 0.083% | 6.4% | 29.69 | 63.71 | 30.4 |
| Cells, stored inverse | 1 | 0.053% | 2.2% | 6.07 | 19.92 | 117.6 |

**Design.** Each round proposes a change per patch, traces it once through the fixed ray list, and picks the step by exact 3 × 3 minimisation of a weighted residual. The network trained on 160 random rooms from that residual alone. The three test layouts were never used in training. exact-3 is a reconstruction from its description because the original code was not found.

**Why it works.** A move that is constant per wall cell can be carried by a table of ray counts per cell, which gives the same transport as the ray list in 0.28 ms instead of 4.5 ms. The network only sees averages, so it cannot tell how the two sides of a doorway exchange light. The coarse solve can.

**Limits.** Small matte rooms, at most 696 wall cells. The table and inverse add 19 ms at the 72 grid whenever surfaces move, on top of 31 ms for the ray list. The guarantee that error never rises holds inside the solve. For the shown image it needs the strict variant with two gathers, which has not been timed cleanly. Timings had p95 values two to three times the median, and a later run was discarded because of other load.

## Template for the next entry

- Date, run ID, question and decision criterion
- Change since the previous run and controls held constant
- Data split, scene and sample seeds, hardware, training and evaluation budgets
- Archive link, exact commands, metrics, timings and image links
- Paired comparisons, failure cases, checks and uncertainty
- Decision, unresolved questions and next experiment

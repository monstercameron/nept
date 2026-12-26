# When does learned light transport earn its cost?

NePT project · Final technical monograph · 26 December 2026

## Abstract

**Does prediction buy frames once a renderer already reuses light?** We studied this question in diffuse rooms, moving-object CUDA scenes and a playable WebGPU shoothouse. In two still views, a cached patch renderer took 311 and 316 ms to reach slightly lower measured error than a classic tracer took 652 and 641 ms to reach. Replacing just the learned update told a different story. Cheap deterministic updates could recover much of the result. In the fastest matched 1080p shoothouse tour, the learned renderer delivered **99.64 frames/s** and an inference-free control delivered **102.20 frames/s**. Reversing execution order preserved the direction of this small difference. In a separate, earlier image study, learned reconstruction reduced edge error by 3.9% against a motion-aware analytic filter. No study establishes a neural advantage in throughput at matched final quality.

The strongest practical results came from reusing transport, grouping related queries, and identifying exactly when a cached shadow becomes invalid. The clearest negative result came from screen-space tiles. A predictor identified safer samples to omit, yet even a shader that skipped half the positions without paying for the predictor failed to increase elapsed throughput. We release both complete renderer configurations and the evidence for the rejected approaches.

## 1. Research questions

The original hypothesis was that a learned iterative optimizer could use the pattern of recent corrections to advance light transport farther per unit time. Three comparisons are needed to interpret that claim.

1. **Algorithm.** Can an entire cached renderer outperform a camera path tracer at comparable image error?
2. **Attribution.** Holding rays, geometry and history rules fixed, what changes when inference is replaced with a competitive deterministic rule?
3. **Deployment.** Do the saved operations outweigh inference, data movement, scheduling and recovery from bad predictions in a complete moving scene?

For the first question a high-sample reference and a timer suffice for a particular view. For the second we need matched substitutions. For the third we need images and elapsed time from the same operating conditions. Where the archive lacks that conjunction we report the two measurements separately. A faster complete algorithm leaves the other two questions open.

### Relation to prior work

[Kajiya (1986)](https://doi.org/10.1145/15922.15902) formalized the rendering equation. [Goral et al. (1984)](https://doi.org/10.1145/800031.808601) modeled diffuse exchange between surfaces. Shared estimates of incoming light have a long history in [irradiance caching](https://doi.org/10.1145/378456.378490), [precomputed transfer](https://doi.org/10.1145/566570.566612) and [dynamic probe fields](https://jcgt.org/published/0008/02/01/). The patch experiments inherit this reuse across camera samples.

[Zhou et al., Neural Deformable Optimizer, v2](https://arxiv.org/abs/2612.31513v2) motivated predicting an update from local state and history. The connection is algorithmic. An elastic vertex has inertia and contact constraints. In a stationary diffuse solve, previous lighting is an initial estimate, and a distant wall can affect the residual in one gather. A cloth residual improvement supplies no expected speed ratio for this task. The shoothouse separately uses NeDO weights for actual cloth.

[Neural Radiosity](https://doi.org/10.1145/3478513.3480569) represents a radiance solution, [neural radiance caching](https://doi.org/10.1145/3450626.3459812) predicts a continuation, and [path guiding](https://doi.org/10.1111/cgf.13227) selects directions. Our initial network predicts solver coefficients. The browser networks mainly control reconstruction, closer to [variance-guided filtering](https://doi.org/10.1145/3105762.3105770) and [neural temporal sampling](https://doi.org/10.1111/cgf.13919). We claim no priority for those techniques. The contribution here is an empirical comparison of where inference pays in these implementations.

## 2. Transport model

For one color channel let F average the destinations of a fixed set of cosine-weighted rays, R be diagonal diffuse reflectance, e emitted radiance, and x reflected radiance. The fixed point and its residual are

```text
x = R F (e + x)
r = R F (e + x) − x
A = I − R F
```

For a row-stochastic F and maximum reflectance below unity, the infinity norm of RF is less than one. The fixed point is unique. This bound allows slow convergence as reflectance approaches one. Monte Carlo estimates can violate reciprocity even when the surfaces have equal area. In the [reciprocity check](patch_solver/results/reciprocity.json), replacing sampled transport by its symmetric part changes the problem. An energy derived for symmetric exchange can therefore reward the wrong answer.

### A learned direction with an exact step

For strictly positive reflectances take W = R⁻¹. Minimize the weighted squared residual Φ = rᵀWr. With D containing a proposed direction, a broad room correction and the preceding move, put B = AD. Linearity on fixed rays gives

```text
r(x + D a) = r(x) − B a
(Bᵀ W B) a = Bᵀ W r
```

The normal equations have three unknowns per channel. The zero move is feasible. An exact minimum cannot raise this objective, and the implementation checks for a measured decrease before accepting an update. With stored images of the other directions, each round needs one new gather. The initial residual costs one gather, and changing surfaces may require setup again. Fresh random rays change the objective. Displaying an extra bounce, clipping, geometric discretization and tone mapping can all separate solver residual from image error.

The [first model](runs/2026-12-25-001/solver.py) emitted three global coefficients per channel. The [per-patch model](patch_solver/README.md) shared 1,307 parameters across patches, channels and rounds. It received current and previous residuals, the last move, multiscale averages, albedo and step information. Training minimized log residual over three rounds in 160 random rooms. The exact-3 control used the residual direction and the same step solve. This control was reconstructed from a description. The original implementation was unavailable.

## 3. Measurement design

| Quantity | Reference or clock | Main blind spot |
| --- | --- | --- |
| Patch relative L2 | Converged solution on the same fixed rays | Sampling and patch discretization are shared |
| Still camera relative L2 | Independent 8,192-path estimate, linear non-emitter RGB | Finite path depth and reference noise |
| Display RGB RMS | Dense renderer at matched poses, 8-bit levels | Same material and lighting approximations |
| Temporal and edge RMS | Changes in luma residual and selected horizontal gradients | Saved poses can miss short flashes |
| GPU span | First through last GPU timestamp | Excludes some waits seen by the application |
| Native render FPS | Timed submitted frames divided by elapsed seconds | Excludes shared simulation and browser presentation |

The primary hardware was one NVIDIA RTX Spark N1X on Windows. Camera outputs, solver timings and whole-renderer measurements have different denominators. We compare rates within matched pairs. Relative L2 is the norm of the difference divided by the reference norm. A percentage on a dark patch can be large when its contribution to final display color is small. We include local failures and absolute display errors where available.

The 1080p [paired replay](../demo/tools/quality/paired.mjs) used seed 23, 3,600 simulation frames, a shared Jolt trajectory, 29 shots and twelve circuit cuts. Each renderer had independent histories. Alternating 60-frame blocks reduced long-term drift. Dropping the initial block left 3,540 frames per arm. The reverse runs changed creation and submission order. The timers include submission and waiting, excluding shared physics, initialization, readback, HUD and presentation. Cloth motion can diverge between solvers. We therefore compare complete alternatives here and isolate single rendering models separately.

**Unit of replication.** Frames share history and scene state. The thousands of frames are correlated observations inside a replay. There are only two orderings per main control, one trajectory and one device. We report descriptive differences. Treating each frame as an independent replicate would give unjustified confidence.

## 4. CUDA findings

### Fewer updates did not guarantee lower cost

On 16 held-out rooms the original learned rule achieved 0.440% mean patch error after four steps, against 1.320% for a uniform correction. Four learned steps took 6.59 ms per batch. Eight uniform steps took 1.28 ms and reached 0.107%. Construction of the operator was excluded. At 32 fresh samples per patch, a damping schedule reached 1.783% versus 1.877% for the noise-trained rule after 16 steps. [Recorded curves and timings](runs/2026-12-25-001/results/)

The two complete 384 × 384 renders below include light-link construction. Timings are medians over seven trials of the same sample sequence. The 8,192-path reference used disjoint path indices. The fine grid contained 136,704 patches.

| Method | Room 10138 ms | Error | Room 80722 ms | Error |
| --- | ---: | ---: | ---: | ---: |
| Classic, 2,048 paths per pixel | 651.61 | 1.490% | 641.09 | 1.446% |
| Cached, 72 cells per wall axis | 85.81 | 1.774% | 98.58 | 1.521% |
| Cached, 144 cells per wall axis | 311.05 | 1.337% | 316.36 | 1.251% |

[Still images, differences and timing records](runs/2026-12-25-003/resolution/) show a complete algorithm advantage at two operating points. The cache shares work over many pixels. On 64 rooms, twelve constants averaged from the model reached 0.736% patch error versus 0.505% with live inference, with little visible difference in two simple views. The still comparison cannot assign the twofold gain to the network.

### Reuse and reduced sampling

With a moving lamp in the divided room at grid 72, previous lighting raised the recorded rate from 14.9 to 67.8 FPS. The p95 frame still took 17.38 ms. Updating only affected paths with four moving spheres at 128 camera samples raised 82.1 to 112.2 FPS. Both sides of that comparison used a learned step.

In the orbital scene, predicting 90% of diffuse patches raised 73.17 to 108.33 FPS with higher error. A fixed blend ran about as fast. The learned rule reduced mean lighting error by 15.7% against that blend. Changing the rough-metal camera sampling raised 119.95 to 213.73 FPS in another run. The learned blend reduced image error by 4.7% against its fixed counterpart. These ratios arise from different workloads and cannot be multiplied. [Experiments 006–017B](DEVLOG.md) also record a repeat varying from about 249 to 127 FPS without an isolated cause.

### Harder doorway test

The 72-grid doorway used 44,544 patches, 4,096 rays per patch, a moving rear lamp and a jump. The reference converged on the same rays.

| Method | Full gathers | Mean error | Jump error | FPS |
| --- | ---: | ---: | ---: | ---: |
| Exact-3 | 4 | 0.106% | 7.2% | 33.1 |
| Learned direction | 4 | 0.083% | 6.4% | 30.4 |
| Coarse cells, stored inverse | 1 | 0.053% | 2.2% | 117.6 |
| Coarse cells plus full correction | 2 | 0.014% | 0.5% | 64.4 |

The learned direction improved the four-gather solution. At a particular threshold three learned gathers could beat four classical gathers. The coarse method had a larger advantage because its table captures how wall regions exchange light. A move constant on each cell can use counts of ray destinations per cell. The operator retains long-range coupling without revisiting every ray. The measured gain belongs to fixed geometry. [Doorway images and controls](patch_solver/README.md) include the jump frame where the far room remains too bright.

## 5. Range 20

The browser uses WebGPU compute and rendering passes over the range mesh. Direct visibility, reflected hits and cached bounce still rely on rays. Lighting jobs are staggered across frames. Each receiver can retain twelve pairs of indirect hits. Two coverage planes preserve silhouette detail. The [renderer](../demo/src/range/renderer.js) combines these estimates with a moving camera, rigid bodies, deforming fabric, transient light, exposure and a 180° shutter.

| Network | Parameters | Responsibility | Matched replacement |
| --- | ---: | --- | --- |
| Surface light | 314 | Correct stale surface lighting | Hold the last observation |
| Reflections | 380 | Mix neighbors, current samples and history | Motion-dependent blend |
| Shadows | 95 | Choose spatial and history weights | Analytic history rule |
| Display | 362 | Reconstruct and stabilize final pixels | Constant weights or motion-aware temporal filter |

The four models total **1,151 weights and biases**. They make bounded choices within the renderer. Geometry tests and visibility are still essential. A separate network drives cloth. In both complete inference-free controls, five classical constraint sweeps remain and two learned cloth steps are skipped. Startup validation still reads checkpoints. [Preset source](../demo/src/range/presets.js) and [shader generation](../demo/src/network.js) document the boundary.

### Matched throughput at 1920 × 1080

Each GPU cell reads learned / control in milliseconds. FPS is elapsed native rendering throughput. The order labels follow the recorded paired study.

| Control | Learned FPS | Control FPS | GPU mean | GPU median | GPU p95 |
| --- | ---: | ---: | --- | --- | --- |
| Fixed | 95.42 | 102.03 | 8.06 / 7.57 | 7.80 / 7.41 | 10.55 / 9.50 |
| Fixed, reverse | 79.88 | 78.94 | 9.34 / 9.23 | 8.45 / 7.93 | 13.89 / 14.16 |
| Analytic, reverse | 99.64 | 102.20 | 7.75 / 7.49 | 7.54 / 7.14 | 10.16 / 10.42 |
| Analytic | 86.24 | 87.23 | 8.75 / 8.60 | 8.06 / 7.73 | 13.43 / 13.76 |

[Paired timings](range-1080-pairs.json) · [Protocol and interpretation](RANGE_FPS.md)

Analytic throughput exceeded the learned renderer by 2.57% and 1.15% in the two orders. A separate identical-code pair differed by 1.7%. This is evidence of variability, insufficient to estimate a confidence interval. The analytic arm had the lower average GPU cost and the higher p95 in both orders. Cloth accounted for a consistent 0.27–0.32 ms difference. The entire lighting estimate pass changed by less than 0.004 ms. The paired data give no support to a 50% neural acceleration.

### Similarity and accuracy answer different questions

A separate [503-image comparison](range-1080-difference.json) sampled all switches and 145 flash frames. The two current renderers differed by 0.59 RGB levels on average in absolute value and 3.46 RMS on a 255-level scale. In 1.27% of pixels at least one channel differed by more than eight levels. Frame 2128 reached 12.50 RMS. Neither image is ground truth. Divergent cloth poses contribute to this difference.

The [earlier dense comparison](../demo/results/quality/tour/ablation.json) used 25 poses on each of four development paths at 768 × 432, with cloth disabled. It evaluated walking, panning, removal and sliding. The reference refreshed every vertex for 192 visits, doubled each image dimension and traced a 4 × 4 grid per eligible subpixel. Lower is better in all columns.

| Substitution | RGB RMS | Temporal RMS | Edge RMS |
| --- | ---: | ---: | ---: |
| All four learned | 3.567 | 2.540 | 11.073 |
| Hold surface light only | 3.584 | 2.540 | 11.076 |
| Fixed reflection rule only | 3.578 | 2.549 | 11.068 |
| Analytic shadow rule only | 3.539 | 2.533 | 11.088 |
| Fixed display weights only | 4.155 | 3.504 | 15.805 |
| All fixed | 4.155 | 3.502 | 15.834 |
| All fixed plus analytic display | 3.587 | 2.537 | 11.523 |

| Analytic | Learned | Dense reference |
| --- | --- | --- |
| ![Hand-written filter on the walk](../demo/results/quality/tour/analytic.png) | ![Learned display on the walk](../demo/results/quality/tour/learned.png) | ![Dense reconstruction of the walk](../demo/results/quality/tour/reference.png) |

*Figure 1. Matching crops of walk frame 49. Inspect the target rings and bottle edges. The source images are available at their recorded size.*

The large 14.1% RGB improvement against fixed weights shrinks to 0.6% against the stronger filter. Temporal RMS slightly favors the analytic filter. Display reconstruction accounts for most of the gain against the weaker control. The shadow substitution even improved aggregate RGB. These data support offering both modes. They cannot establish perceptual equivalence or assign a quality score to the later 1080p tour.

## 6. Where the frame went

### Screen-space clusters

One decision per tile might amortize inference over several rays. In the [tile study](RAY_CLUSTERS.md), a 257-parameter 14 → 16 → 1 SiLU model ranked the risk of omitting half of a tile's active positions. It saw a pilot sample and variation in geometry, motion, material and lighting. It trained for 600 Adam updates with one seed on six paths and was evaluated on eight separate development paths. All came from the same room, four frames per path at 640 × 360. Hidden results supplied targets only.

| Signal at 50% of eligible tiles | Active positions omitted | Pilot RMS | Surface rule | Learned | Hindsight |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4 × 4 shadow | 22.94% | 0.1853 | 0.1840 | 0.1653 | 0.0190 |
| 4 × 4 reflection | 22.26% | 0.0461 | 0.0459 | 0.0383 | 0.0025 |
| 8 × 8 shadow | 20.23% | 0.0894 | 0.0900 | 0.0933 | 0.0548 |
| 8 × 8 reflection | 18.98% | 0.0225 | 0.0227 | 0.0226 | 0.0039 |

The smaller tiles contained a learnable signal. With more pilot values on larger tiles, a variation rule matched or beat the model at this budget. Errors concern omitted blocked shares or log reflection values. The hindsight column uses unavailable rays. [All budgets and failure counts](ray-clusters.json)

A separate GPU control unconditionally omitted half the positions, paying no classifier cost. The trace pass improved in 54 and 55 of 59 blocks. Mean whole-frame GPU spans fell from 9.810 to 9.725 ms and from 9.108 to 8.981 ms. Elapsed throughput changed from 77.23 to 74.87 FPS and from 84.07 to 83.68 FPS. Waiting outside the timestamp span increased. This was a cost screen without an image-quality check. It neither timed a deployed tile model nor established an upper bound on every possible implementation. The release keeps the original samples. [GPU records](range-half-trace.json)

### Reorder the work and repair stale shadows

Directional ordering groups surface jobs by position, normal and initial ray sector. Visibility rays can terminate at the first blocker. Reflection rays still need the nearest hit. The [integrated traversal comparison](TRAVERSAL.md) saved 0.37 ms of mean GPU time with exact agreement on [503 sampled images](traversal-1080-pixels.json). The elapsed rate difference was about one FPS, within observed variation. This change remains enabled.

The most visible repair concerned a stationary receiver. A sliding can moves its shadow over wood with zero screen velocity. A filter can keep 97.8% of that wood's old color. The renderer now checks the swept region of a moved rigid blocker, compares eight strip positions at old and new poses, and retraces through the full scene when the blocked count changes. This invalidates a specific history sample while preserving nearby stable wood.

| Original | Checked | Dense shadow |
| --- | --- | --- |
| ![Old shadow trailing the can](../demo/results/quality/shadow-trail/14-24-baseline.png) | ![Recomputed blocker visibility](../demo/results/quality/shadow-trail/14-24-crossing.png) | ![Dense strip shadow](../demo/results/quality/shadow-trail/14-24-reference.png) |

*Figure 2. Frame 24 at 720p. The three crops show the same wood under can 14. Open the individual images for full detail.*

| 1080p motion | Moving region RMS before → after | Steady wood variation before → after |
| --- | --- | --- |
| Bottle 11, 32 cm | 18.56 → 1.69 | 0.062 → 0.085 |
| Bottle 8, 14 cm | 19.06 → 1.44 | 0.063 → 0.076 |
| Can 14, 12 cm | 31.47 → 2.61 | 0.061 → 0.065 |

A broader refresh reduced moving error further at 720p but failed the flicker limit in every slide. The selective change cost about 0.06 ms in reconstruction on the moving tour. That tour rarely activates the stationary-camera case. Thin occluders, deformation and rotations preserving bounds remain limitations. [Study and failed controls](SHADOW_HISTORY.md) · [1080p data](../demo/results/quality/shadow-trail/1080p.json)

Fixture-specific sample history also reduced first-frame RGB RMS after a switch from 1.572 to 1.197 over ten held-out masks. Temporal variation rose from 0.077 to 0.085. One local target error fell from 37.73 to 8.45, while the new worst square elsewhere still measured 26.59. The [lighting report](TRANSPORT.md) documents the subsequent artistic change to the strip distribution, the flashlight test and the remaining dark sights.

## 7. Alternative formulations

These studies used different scenes, metrics and clocks. Their decisions are local to each workload.

| Study | Decisive observation | Disposition |
| --- | --- | --- |
| [Wavelet tables](wavelet/README.md) | With fixed geometry on two doorway seeds, a compressed method took 37–38% of the two-pass cell time. Rebuilds cost 11–13 times as much as the cell approach. | Useful under fixed geometry. Excluded from moving props. |
| [Selective diffuse updates](transport_controls/README.md) | Updating one eighth of cells by variance gave 0.472% error against a 0.453% hindsight choice on 32 validation rooms. | Little remaining margin for ranking under this correction formula. |
| [Circuit mixing](transport_controls/circuit-mixer.md) | Stationary outage error was 6.8%. The floor near the old crate position reached 182% in the four-outage analysis. | The 0.050 ms mixing pass cannot repair stale visibility. Retain live bounce. |
| [Taught mover bounce](MOVER_BOUNCE.md) | The uncompressed room-only field missed the 15% typical error threshold in both poses at 19.4% and 19.3%. | Stopped before fitting a network or deploying a grid. |
| [Mover recovery](mover_bounce/AFTERMATH.md) | A one-time 24-ray refresh reduced early errors by 38% on crates and 54% on a bottle and can. Machinery missed the one-third threshold. | Partial recovery with unresolved floor error. No FPS claim. |
| [Gradient reconstruction](gradient/README.md) | Weighted reconstruction cut doorway error from 15.1% to 3.4% at equal path counts. A network was fastest in zero of eight reconstruction timings. | Preserve the classical result. Equal path count leaves reconstruction cost unpaid. |
| [Specular paths](manifold/README.md) | A learned step improved recovery from poor starts, but a hybrid Newton finish took 1.7–7.7 times tuned Newton time on three timed scenes. | Reuse previous paths where possible. |
| [Smoke diffusion](SCATTERING.md) | At a 5% solver target, scaling previous light and using red-black relaxation took 2.44 ms versus 6.27 ms for learned initialization with multigrid, averaging six clip medians. | Even converged diffusion differed from path tracing by 8–23%. These are solver timings. |
| [Frozen cloth weights on photons](PHOTONS.md) | Normalized image RMSE rose from 0.441 to 0.463. Original landings won all four fresh scenes. | Optimizing spacing erased some real light concentration. |
| [Sliding samples](SLIDING.md) | At 2,304 queries per frame, fixed, 40-step sliding and history insertion scored 0.608%, 0.167% and 0.135% mean error on 28 development scenes. | Stopped before neural training. The 52 reserved scenes stayed sealed. |

The [L1 reconstruction prototype](gradient/l1/README.md) and [separate moving-caustic design](photon_relaxation/README.md) are untested. The [NeDO transfer audit](transport_controls/nedo-transfer-audit.md) is analysis only. Proposed condition numbers and early handoff estimates without matching measurements are excluded from the findings.

## 8. Discussion and conclusion

A useful decomposition of frame time is the cost of tracing, maintaining reusable state, inference, reconstruction and synchronization. A predictor must remove work on the critical path. If its only benefit is a smaller residual after a fixed number of gathers, it can improve an image while leaving every expensive gather in place. If removing half the samples saves about a tenth of a millisecond over a complete frame, scheduling a second pass can consume that margin. These observations explain why solver convergence, sample count and FPS often moved in different directions.

Representation error was another limit. An empty-room field cannot distinguish two scenes with the same point, normal and circuit mask but different occluders. A deterministic predictor must return the same output for both. Compression cannot recover the missing state. Conversely, a shadow repair that observes which blocker moved has information that receiver velocity alone lacks. The can example shows the practical value of that extra observation.

**Scope.** This is a single-device engineering study with development-set reuse, multiple candidate selections, uncontrolled background load and no human perceptual trial. Some references converge under the same approximate renderer. Other tests use a noisy independent path tracer. There is no independent physical validation of the range's artistic lighting, no broad hardware sample and no direct same-quality comparison against a production path tracer in the shoothouse. No statistical significance, universal impossibility or state-of-the-art claim follows.

**Release decision.** Keep the full learned path as the quality-oriented entry and expose the fastest measured analytic alternative. Both use directional scheduling, early visibility termination, fixture-aware history, full screen sampling on the original rotating pattern and moving-shadow repair. Experimental tables, tile skipping and proxy solvers stay outside the game. The evidence supports faster rendering through reuse and selective work. It does not establish a neural FPS advantage over the strongest control.

## 9. Evidence and reproducibility

The [numbered log](DEVLOG.md) records methods, failed attempts, commands and units. The [WebGPU log](../demo/DEVLOG.md) tracks renderer changes. Historical instructions describe their recorded revisions. No additional runs were made for this synthesis.

| Entries | Evidence |
| --- | --- |
| 001–005 | [Optimizer](runs/2026-12-25-001/), [camera comparison](comparison/), [resolution](runs/2026-12-25-003/), [neural isolation](runs/2026-12-25-004/), [partitions](runs/2026-12-25-005/) |
| 006–009 | [Temporal reuse](runs/2026-12-25-006/), [Cornell materials](runs/2026-12-25-007/), [object motion](runs/2026-12-25-008/), [selective links](runs/2026-12-25-009/) |
| 010–014 | [Model](model_results/), [reconstruction](reconstruction_results/), [shapes](shape_results/), [1080p](hd_results/), [orbital transfer](orbital_results/) |
| 015–018 | [Skipped patches](predict_results/), [90% prediction](predict90_results/), [reflected rays](ray_results/), [direction and coarse solves](patch_solver/) |
| Transport | [Visibility changes](transport_controls/MOVING.md), [closure](transport_controls/range-closure.md), [transfer](transport_controls/range-transfer.md), [mover context](mover-context/), [mover measurements](mover_bounce/), [compressed tables](wavelet/) |
| Related solvers | [Gradient](gradient/), [manifold](manifold/), [smoke](volume_fld/), [photons](photon_nedo/), [sliding grid](sliding_samples/), [independent insertion control](sliding_control/) |
| Renderer | [Optimization](../demo/results/optimization/), [shadows](../demo/results/shadows/), [stability](../demo/results/stability/), [coverage](../demo/results/quality/coverage/), [lighting and image studies](../demo/results/quality/), [tour](../demo/results/quality/tour/) |
| Timing checks | [Traversal pairs](traversal-pairs.json), [integrated traversal](traversal-integrated.json), [complete renderers](range-1080-pairs.json), [image comparison](range-1080-difference.json), [half sampling](range-half-trace.json) |

**Archive policy.** The [manifest guide](runs/README.md) explains how to reconstruct source snapshots. Sixteen archived manifests cover 001 and 003–017. Entry 002 has a comparison page, and 018 has its own study directory. Intermediate frames, generated training data, duplicate videos and scratch captures are omitted. Published summary files, selected images, model files and differing source snapshots are retained. [Environment and limitations](README.md) · [Native protocols](../demo/tools/quality/README.md) · [Build and publication](../site/README.md)

From the repository root, use `python research/verify_runs.py` to verify archived sources, `npm ci` and `npm test` for application checks, then `npm run pages` for the publication. Run `go test ./...` and `go vet ./...` inside `site`. These checks validate the release and archive structure. They do not reproduce the GPU timings.

The [companion methods article](https://monstercameron.github.io/nept/research/) includes an interactive network example, the original convergence plot and the [full bibliography](https://monstercameron.github.io/nept/research/#references). [Download BibTeX](https://monstercameron.github.io/nept/research/references.bib).

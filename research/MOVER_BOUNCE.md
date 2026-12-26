# Range 20 · Taught bounce light for moving props

26 December 2026 · [Research index](README.md) · [Live transport results](TRANSPORT.md)

**Decision after the settled comparison.** Keep the live solver. The field we proposed teaching to a network already misses the 15% typical error target before compression. We stopped before training, baking the grid or writing runtime inference. There is no measured gain in frame rate. The [implementation and results](https://github.com/monstercameron/nept/tree/b09a5f1e54e06c924bd66e43920e655b75bdd67d/research/mover_bounce) use native WebGPU with the range's own shader code.

Source review identified 18,403 mover vertices and a separate 2,688 fabric vertices within the shell group. The offline implementation excludes rest-pose cloth from static training. It supports both the proposed per-path gain of 0.462416 and the effective 0.924832 implied by the live sum over pairs. Check each bounce separately. A final scale factor cannot correct a multiplier that compounds with depth.

**Question.** Can a moving bottle, crate or hanging disc pick up the right ceiling bounce on the first frame at its new position? Train a small network offline with a path tracer. Evaluate the network at a world position and normal, then sum the RGB responses for the live ceiling circuits. A regular grid can store the same information. The experiment has to decide whether either method earns its cost.

**What this buys in principle.** A stored field can answer a new query immediately. The current [gather schedule](../demo/src/range/schedule.js) normally refreshes kinds 14–22 every three frames and loose props every twelve, with exceptions for startup and changes. A stored field also has a hard limit. Identical positions, normals and switches produce identical predictions whether or not a nearby crate blocks incoming light. Measure that failure separately from training error.

## Two settled poses

The study sampled all 18,403 rigid mover vertices at clock times 2 and 17 seconds in the same room. Both poses have the same loose props. The reference used the vertex transport in `ec136df`. Later changes to airborne debris and smoke preserve the scalar surface lamp calculation by source inspection. Each cell gives pooled RMS / median relative RGB error in percent. Vertices darker than 1% of the RMS reference level count toward RMS only.

| All circuits on | [Pose A](https://github.com/monstercameron/nept/blob/b09a5f1e54e06c924bd66e43920e655b75bdd67d/research/mover_bounce/results/p2-score.json) | [Pose B](https://github.com/monstercameron/nept/blob/b09a5f1e54e06c924bd66e43920e655b75bdd67d/research/mover_bounce/results/p3-score.json) |
| --- | ---: | ---: |
| Full scene vs live, practicals included | 5.9 / 6.0 | 6.4 / 6.0 |
| Room only vs live ceiling, fixed primary fixture | 76.1 / 19.4 | 69.2 / 19.3 |
| Room only, original strip rule and original gain | 82.2 / 51.3 | 77.0 / 51.3 |

The constant-field check gave a live/reference ratio of 1.0000 with a per-ray gain of 0.924832. With just one circuit on, room-only median error rose to 32–41%. About one in five rays from mover vertices hit a prop, including 12.6% that hit the receiver itself. A room-only teacher misses the light a crate blocks or reflects, even if a model copies the teacher exactly.

Including rest-pose fabric and using a dense capped reference in place of the live ceiling estimate brought the median below the gate at 12.7–12.9%, but RMS remained near 69–76%. This sensitivity is why we report both measures. These results concern the specified teacher. They do not establish a lower bound on all possible networks, or tell us how much error the live solver has immediately after motion. The next comparison measures those first four frames directly.

## First four frames after a crate moves

**First event.** Refreshing all 24 links once on the moved crate cut its early bounce error by 46% relative to live. Four fresh rays made the error worse (70.2%). Refreshing the crate alone left the largest error behind at its old position. This test measures light quality only.

| Visible receivers | Vertices | Live | Refresh crate, 24 rays | Crate already there | Live / refresh error relative to total diffuse |
| --- | ---: | ---: | ---: | ---: | ---: |
| Crate | 12 | 49.80% | 26.97% | 24.66% | 1.83% / 0.99% |
| Near old position | 54 | 130.79% | 131.54% | 31.35% | 3.18% / 3.20% |
| Near new position | 23 | 61.62% | 61.55% | 26.40% | 1.47% / 1.47% |
| Distant room | 1,316 | 19.38% | 19.38% | 19.48% | 0.81% / 0.81% |

For the single stationary jump called `crate-out`, pool RGB squared errors over visible vertices and frames 1–4, take the relative RMS per trial and average eight trials with independent ray offsets. The first three scores use ceiling bounce as the denominator. The final column divides that same error by the total diffuse reference RMS. Neither measure describes final screen pixels. The resident control starts with the crate in its final pose, so it measures the remaining sampling and solver error without a move.

Near the old position, live error was still 132.13% at frame 12 and 42.52% at frame 240. About three quarters of visible vertices kept exactly the same raw RGB through frames 1–4, even in the resident control. Unchanged RGB alone cannot identify a lighting error.

[Protocol and limits](https://github.com/monstercameron/nept/blob/3a10605066106b3a0e7afd0625b0ec2eadc66bc5/research/mover_bounce/AFTERMATH.md) · [Original scores](https://github.com/monstercameron/nept/blob/3a10605066106b3a0e7afd0625b0ec2eadc66bc5/research/mover_bounce/results/m2-partial-scores.json) · [Recovery data](mover-context/crate-out.json)

From the research folder run `python -m unittest test_mover_recovery`. To reproduce the table, run [mover_recovery.py](mover_recovery.py) on the generated `scratch/m2/crate-out.json` with its sibling `.f32` capture. The analyzer reads raw indirect RGB before filtering. The dense reference uses 4,096 paths in the final pose.

## Completed motion and switch tests

The [full study](https://github.com/monstercameron/nept/blob/0a5a5bfa3b3ce966dfae1078980564af497a5880/research/mover_bounce/AFTERMATH.md) ran all registered events with eight ray offsets on the same renderer revision. A jump refreshes its vertices once. A moving prop refreshes them on each frame of motion. Compare ceiling bounce at visible vertices over the first four frames. Paired numbers show raw values followed by the one-ring filtered result.

| Event family | Live error relative to resident | Reduction from 24 new rays per vertex |
| --- | ---: | ---: |
| Three crate moves | 2.2× / 2.1× | 38% / 37% |
| Bottle and can in flight | 3.4× / 5.6× | 54% / 63% |
| Disc, wheel and belt | 1.7× / 1.5× | 14% / 14% |
| Circuit cuts | 1.4× / 1.2× | No refresh tested |

The machinery family missed the one-third threshold. Looking at individual events afterwards, the disc improved by 49% raw while both wheel and belt got worse. A four-ray refresh hurt seven of eight motion events. Ceiling bounce fell to zero on full blackout. The uncompressed empty-room field beat the 24-ray method on all three crates, the bottle, can and disc, but it already failed the settled comparison above. These results support investigating selective refresh. They do not justify replacing the live solver.

The [separate follow-up](https://github.com/monstercameron/nept/blob/0a5a5bfa3b3ce966dfae1078980564af497a5880/research/mover_bounce/results/f1-scores.json) refreshed the crate and static surfaces within one metre of both positions once. Raw error fell from 49.8% to 21.6% on the crate, 130.6% to 35.0% at the old spot and 61.8% to 44.1% at the new spot. The distant control held at 19.3%. The new spot improved by 29%, short of the one-third target. The radius matched the scoring region and only one move was tested. This involved 2,856 bounce rays in one frame. No GPU time, direct-light error, flicker or display improvement was measured. The demo keeps the current refresh schedule.

## Decision recorded before testing

| Check | Requirement |
| --- | --- |
| First four frames after a move or switch | Reduce mover error by at least one third relative to the live solver. Report moves and switches separately. |
| Paired 1920 × 1080 tour | Add at most 0.2 ms to whole-frame GPU time. Report median and p95, including all supporting work. |
| Simple alternatives | Beat the probe grid on error or time and compare with spending the same time on more mover rays. A tie favors the grid. |
| Correctness | Exactly zero ceiling response with all twelve circuits off. Preserve other light sources and check for leaks and flicker. |

The primary comparison uses linear RGB before tone mapping, on matching visible mover vertices against a dense solve of the same pose. For each event, take the square root of summed squared RGB differences divided by summed squared reference RGB across frames 1–4. Report per-event values and equal-weight means by event family. Score a fully dark reference in absolute units separately. Also report the median per-vertex relative error, the number of dark samples excluded from that ratio, and matched image crops. Keep the same reference and scoring mask across methods.

Drop the network if the grid matches it or extra rays give an equally good result at the same cost. The grid must clear the quality, cost and correctness checks in its own right. Otherwise keep the current solver. Record changes to this protocol before collecting the corresponding data.

## Evidence supplied with the proposal

These are reported results from a separate CPU path tracer using the static export. The original scripts and weights were unavailable at registration. The numbers are context for designing the test. They have no bearing on measured WebGPU frame time yet.

Each column used 2,000 unseen points and an 8,192-path reference. Cells give reported RMS / median error in percent.

| Method | Air, all on | Air, one on | Surface, all on | Surface, one on |
| --- | ---: | ---: | ---: | ---: |
| 48,000 stored points of matching type | 16.6 / 9.2 | 24.3 / 18.9 | 18.4 / 8.0 | 25.9 / 17.8 |
| Surface training only | 44.1 / 31.9 | 56.1 / 76.1 | 19.4 / 9.8 | 26.9 / 37.1 |
| Surface and air training | 17.8 / 9.3 | 25.1 / 38.1 | 19.4 / 9.3 | 26.4 / 33.9 |
| Mixed training with dim-circuit loss | 17.9 / 7.8 | 26.0 / 20.7 | 22.5 / 8.7 | 29.6 / 20.9 |

Surface-only training failed in open space. The dim-circuit loss improved typical one-light error but increased surface RMS. The two half-references reportedly differed by 7.1% RMS for all-on air samples. Under independent, equal-variance noise this suggests roughly 3.55% RMS for the full reference. Recheck with independent seeds. One room and one training seed cannot establish generalization.

## How much error is unavoidable?

In the [circuit mixer study](TRANSPORT.md#circuit-mixer-and-lights-out-test-plan), a 2.8 m crate move left 182% error on nearby static surfaces at the old location. That was a measurement on the floor and surrounding geometry. The crate jump above tests the moving receiver separately.

Hold a bottle, its normals and the light mask fixed. Move a second object close enough to block light. Let **A** and **B** be dense RGB answers for the same bottle vertices before and after. The proposed network and regular grid see identical inputs in both states. Even an ideal predictor must give one answer **P**. The average squared error over the two states is

```math
\tfrac12(\lVert P-A\rVert^2+\lVert P-B\rVert^2)
=\lVert P-(A+B)/2\rVert^2+\tfrac14\lVert A-B\rVert^2.
```

The midpoint is the best possible prediction for this pair. Half the reference difference in RMS units is an error floor for **both** approaches. Repeat each reference with an independent seed to estimate how much of the difference comes from sampling noise. Report this diagnostic separately from the four-frame score. If the missing blocker explains most of the error, increasing the network width cannot fix it.

### What can the first reference run tell us?

The [paired diagnostic](mover_context.py) reads the all-on, uncapped fields from a completed parity run. Compare the full scene to a room with all rigid props removed and the fabric left in place. Then compare the latter to a room without fabric. Both times, query exactly the same positions and normals. Discard the practical lamp channel. The first comparison removes the receiver's own geometry too. It measures sensitivity to the entire set of props. It cannot isolate the effect of moving just one blocker, or establish the minimum error in a real game.

Let D₁ and D₂ be the two independent half-gather estimates of the same difference between frozen fields. The mean of their componentwise product estimates the squared difference with final-gather noise removed. Equivalently, subtract the mean squared half-difference from the mean squared average. Keep negative estimates in the data and leave the ratio blank when the signal is unresolved. For a positive estimate, divide half its square root by the pooled RMS of both measured fields. The result describes the best shared prediction for these two equally weighted inputs. Sampling error in each upstream vertex solve can persist in both halves. Rerun the complete fields with new seeds before treating small differences as reliable.

The midpoint error relative to pooled brightness was **47.5% in [pose A](mover-context/p2.json) and 38.8% in [pose B](mover-context/p3.json)** when removing props. Removing only the fabric from the otherwise empty range gave 2.2% in both poses. These percentages describe the hypothetical pair of scenes weighted equally. They are separate from the 15% median check.

From the research folder, run `python -m unittest test_mover_context` and `python mover_context.py <path-to-mover_bounce/scratch/p2>`, then repeat with `p3`. The breakdown by object kind uses mesh vertex counts. The planned gameplay decision uses visible receivers and four-frame errors.

## First test the teacher

1. Use the static room with representative surface and air samples. Match [lighting constants](../demo/src/range/lighting.wgsl) and [transport](../demo/src/range/transport.wgsl) at the tested revision. Include the installed panels and describe how deforming cloth is excluded from static training. Use the actual strip spectrum, angular lobe, distance fade, shadow test and softened cosine term. The ordinary primary strip uses stratified samples along its length. Secondary strips use their centers.
2. Start with strip power 14.88 throughout. Measure the difference introduced by the upward-facing receiver path, which uses key power 13.122195 for the primary fixture. Its selection can change with the circuit mask. Measure the effect of separately restoring the direct cap of 12 and link cap of 2. Both influence how closely a sum of single-circuit answers can match the live solver.
3. Multiply by diffuse gain 0.462416 once per bounce, including the first. Check normalization explicitly. The live `exchange` accumulates **two** cosine-weighted links per pair and divides by the **pair count**. A path tracer averaging individual paths may therefore differ by a factor of two at one bounce. Compare a constant-radiance case and a one-bounce capture before tuning scale or adding deeper paths.
4. At identical mover positions, compare the settled live field, offline teacher and trained prediction. Use at least three separate single-circuit states plus all twelve on. Separate static-scene mismatch, errors from omitted props and network approximation error. If typical all-on error exceeds about 15%, diagnose it before implementing runtime inference.

The proposed data split uses 24,000 points at 1,024 paths for each of seeds 31 and 32 on surfaces and 33 and 34 in air. Reserve seeds 41 and 42 for independent 2,000-point surface and air sets at 8,192 paths. Each record has 84 floats covering position, normal and two independent halves of 13 RGB channels. Exclude channel 12 for practical lights. Train for a fixed number of steps and publish the settings and seeds. Keep generated arrays and checkpoints out of Git.

## Candidate and rivals

For world position `p`, clamp to the training box with corners (−7.3, −1.2, −2.4) and (7.3, 2.55, 29.6) metres. Count clamped samples separately. Let `q = (p − (0, 0.745, 13.6)) / 4`. Concatenate `q/4`, the XYZ sine then cosine of `q × k × π/2` for k = 1, 2, 4, 8, 16, and the unit world normal. Use three 64-wide SiLU layers and 36 softplus outputs times the export scale.

- **Per vertex.** The 36 → 64 → 64 → 64 → 36 network has 13,028 parameters including biases, about 25.4 KiB in FP16. The original estimate of 18,403 vertices implies 235.6 million multiply-accumulates per update. Recount eligible vertices after mesh preparation. Measure real dispatch cost.
- **Per object.** Evaluate six signed axis directions at the center and blend by the world normal. Try multiple centers on large objects. Compare against the same six-direction interpolation on the grid.
- **Grid.** Bake the same teacher onto 32 × 8 × 64 probes with six directions and twelve circuits. At eight bytes per RGB record this is 9 MiB. Report interpolation, boundary behavior and memory bandwidth.
- **Live controls.** Include the unchanged solver and a version spending the candidate's extra milliseconds on mover rays. Charge updates, lookups, interpolation, history maintenance and any remaining rays.

Circuit `k` uses row `k >> 1`, x = −3.1 for even and +3.1 for odd. Include it when bit `k` of the disabled mask is clear. An empty sum must be exactly zero. Export each layer in output-major order followed by its biases. The supplied design describes twelve numerical fixtures. Generate matching fixtures with the new weights and reject the optional WGSL path if any relative error exceeds 0.001. Keep the evaluator separate from [the small ReLU emitter](../demo/src/network.js).

## Integration boundaries

- Keep walls, benches, floor, gun, direct light, shadow rays and reflections on their current paths. Only replace the ceiling contribution to diffuse bounce at eligible movers. Keep the feature disabled by default. Defer gun, smoke and online training.
- Rigid vertices use valid object IDs above 1 and the current object transform. Ignore hidden objects and padding. [Banners](../demo/src/range/banner-mesh.js) share the shell group and need an explicit deformed vertex range. [Transient debris](../demo/src/range/transients.js) uses separate effect records. Report coverage by type. A rigid-only test cannot stand in for either.
- The live `linkedEnergy` includes practical lamps and prior indirect light. Replacing the entire `newIndirect` value would lose lamp bounce. The next frame also reads that value when a static surface links to a mover. Isolate the receiver's ceiling term, test static feedback and preserve lamp paths. A matched lights-off reference helps diagnose contamination. Caps make subtracting two solves an imperfect decomposition.
- A single writer between `exchange` and `estimate` should handle the candidate path. [Renderer bindings](../demo/src/range/renderer.js) must fit adapter limits. The link rays originate in `gather`. Skipping only `exchange` saves no tracing. Verify the dispatch and count residual rays before describing the ceiling lookup as ray-free.

## Paired scenes

Use the same camera, clock, seed, rigid poses and circuit masks. Alternate order between arms. Keep tuning clips separate from final clips.

| Scene | Record |
| --- | --- |
| Crate displaced 2.8 m | Frames 1–4, 12 and settled, plus the floor at the old position |
| Bottle or disc in flight | Dense per-pose reference, frame-to-frame change error and flicker |
| Cut one circuit, then all twelve | First-frame response, four-frame recovery, exact ceiling zero and surviving lamps |
| Prop enclosed or against a wall | Worst light leak and matched local crops |
| Full uncapped 60-second 1080p tour | Paired whole-frame GPU median and p95, per-pass costs and visible regressions |

This is an application of established radiance caching and precomputed light transport. See [Müller et al., Real-time Neural Radiance Caching for Path Tracing (2021)](https://doi.org/10.1145/3450626.3459812) and [Sloan, Kautz and Snyder, Precomputed Radiance Transfer (2002)](https://doi.org/10.1145/566570.566612). The specific question here is whether an offline, scene-specific field improves short-lived lighting errors on moving receivers at a practical GPU cost.

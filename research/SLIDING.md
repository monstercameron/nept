# Can moving light samples follow a shadow?

26 December 2026 · [Shoothouse measurements](TRANSPORT.md) · [Related photon experiment](PHOTONS.md)

**Question.** Given 2,304 lighting queries per frame, can a connected grid move its samples into better positions than a fixed grid or a method that inserts samples where needed? The objective is a sharper, steadier reconstruction at the same cost. The range still uses fixed surface samples.

The proposal came with a useful warning. Five spring steps reportedly made a moving shadow worse, a long solve helped, and an insertion rule with access to current lighting did slightly better still. We do not have the original scenes, solver or metric. These observations motivate a new test. They are excluded from the measured results.

## Paired result on 28 fresh development scenes

**Stop the sliding solver study before training.** Inserting samples near edges beat the best sliding method in all 28 scenes. Even when both methods had to place every sample before seeing any light from the new frame, insertion won 27 of 28. The 52 final test scenes remain sealed. These are synthetic moving shadows on a plane.

All methods below used 2,304 queries each frame. We scored each on the same 457 × 457 pixel centers in development scenes 14–41. The error is the mean absolute difference as a fraction of reference light, averaged over 40 scored frames per scene, then over scenes. Lower is better.

| Method | Mean light error | Mean query batches per frame | Median CPU time excluding queries |
| --- | ---: | ---: | ---: |
| Fixed 48 × 48 grid | 0.608% | 1 | <0.1 ms |
| Predictive sliding, 5 steps | 0.173% | 1 | 12.8 ms |
| Predictive sliding, 40 steps | 0.167% | 1 | 91.2 ms |
| Insert from history | 0.135% | 1 | 44.3 ms |
| Insert with current measurements and rechecks | 0.117% | 9.9 | 19.2 ms |

The [paired results](https://github.com/monstercameron/nept/blob/0ee441992445b1dd0c1eea1d09fd55e58048b794/research/sliding_samples/results/dev-report.md) cover all 28 scenes. The [separate timing run](https://github.com/monstercameron/nept/tree/0ee441992445b1dd0c1eea1d09fd55e58048b794/research/sliding_samples) used two development scenes and one CPU thread with NumPy. The five-step method was faster on CPU than either insertion method. Other machine activity during timing was unverified.

On the primary subset of 12 moving hard shadows, 40-step sliding had 1.42 times the error of insertion with rechecks (95% paired bootstrap interval 1.33–1.52). Against history-only insertion the ratio was 1.21 (1.14–1.29). Five-step sliding lost every scene to both controls. The small gain from another 35 steps suggests that speeding up the spring solve alone would leave the main quality gap intact. We did not train a network or measure a change in game FPS.

**When a shadow appears**, the last frame has little information about its shape. Over the first six frames of four appearances, five-step sliding averaged 0.444% error, history-only insertion 0.323% and insertion with fresh measurements 0.165%. A GPU implementation has to pay for nearly ten dependent batches to get that last result. The one-batch method is the more useful first candidate for a real-time comparison. Its cost includes updating connectivity and reconstructing the surface.

## Earlier measurements on 14 tuning scenes

The [CPU benchmark and data](https://github.com/monstercameron/nept/tree/e6c27a246501287aa60e223826168d89606ee6ce/research/sliding_samples) show a **70% reduction in mean light error** with five predictive steps at the same query count. The grid estimates motion from its last two reconstructions, moves its samples toward the predicted edge, then measures fresh light in one batch. We chose settings on these same 14 scenes, so the results are optimistic.

| Method | Queries per frame | Moving hard edges | Moving soft edges | All 14 scenes |
| --- | ---: | ---: | ---: | ---: |
| Fixed 48 × 48 | 2,304 | 0.793% | 0.410% | 0.590% |
| Five plain steps | 2,304 | 0.449% | 0.219% | 0.318% |
| 150 plain steps | 2,304 | 0.298% | 0.145% | 0.212% |
| Five steps with a preconditioner | 2,304 | 0.290% | 0.140% | 0.206% |
| Five steps with motion prediction | 2,304 | 0.240% | 0.121% | 0.175% |
| 40 steps with motion prediction | 2,304 | 0.232% | 0.117% | 0.169% |
| Fixed 96 × 96 | 9,216 | 0.391% | 0.133% | 0.254% |

**Decision on learning.** Five predictive steps came within about 3.4% of the longer causal solve. We set a 10% gap as one reason to train a learned update. The [energy audit](https://github.com/monstercameron/nept/blob/e6c27a246501287aa60e223826168d89606ee6ce/research/sliding_samples/results/audit.json) also found only 2–3% typical excess error at the last step relative to the best intermediate step. Neither check justified training.

**Which objective matters?** In 56 audited frames per method, median rank correlation between spring energy and light error was −0.43 for 150 plain steps and −0.12 for 40 predictive steps. Recomputing the target from current light did little to help. The spring stiffness changes as the samples move, so a smaller energy value is an unreliable stopping rule.

In a separate [eight-scene diagnostic](https://github.com/monstercameron/nept/blob/e6c27a246501287aa60e223826168d89606ee6ce/research/sliding_samples/results/direct.json), an optimizer saw the true current image for 400 rounds. It cut hard-edge error from 0.303% to 0.069% in that frame. Holding the resulting positions for one more frame raised error to 0.840%, versus 0.379% for the spring positions. This diagnostic has privileged access and is excluded from the rankings. A future learned placement test should use past observations to minimize error on the next frame and compare against simply shifting the grid with the predicted edge.

## Adding samples where the light changes

The [adaptive control and frozen settings](https://github.com/monstercameron/nept/tree/cffbc433abef312239042be335729d70ccf5eefa/research/sliding_control) passed 21 unit tests. The method splits triangles at their longest edges and checks that both sides of a shared edge agree. An initial set of measurements can locate a new shadow. A history-only variant must choose every position before seeing the current frame.

These are separate **tuning** results on scenes 0–13. Each method tried twelve settings. A batch can contain many light queries. More dependent batches mean more occasions where the GPU must finish one set of measurements before the next positions are known.

| Method | Mean error | Moving hard edges | Mean batches per frame |
| --- | ---: | ---: | ---: |
| Pilot measurements, then refine | 0.115% | 0.153% | 10.2 |
| Pilot measurements plus rechecked history | 0.114% | 0.153% | 9.7 |
| Place from history alone | 0.139% | 0.192% | 1.0 |

The rechecked-history method narrowly won selection. Its margin over pilots alone was just 0.0005 percentage points before rounding. The one-batch version is a separate comparison with the same information available to the sliding grid. A fourth method with free access to the current image is excluded from the rankings.

**Scoring correction.** At 256 × 256 some pixel centers landed exactly on sampling vertices, hiding interpolation errors. On a six-scene check, the original winner measured 0.121% at 256 and 0.181% at 1,423. At 384 the bias went the other way for the new setting, with 0.167% versus 0.145% at 1,423. The researcher withdrew the original run and repeated tuning at 457, which measured 0.146% on that check.

**Decision before the paired run.** Use 457 × 457 scoring for every method on fresh development scenes 14–41 and the later test split. The 2,304-query budget stays fixed. Freeze both sets of settings. Keep the 52 test scenes sealed until the development comparison is reviewed. The sliding table above used 256, so comparing its 0.175% directly with 0.114% cannot establish a win. Neither score measures FPS.

## Why the problem is interesting

**Positions change the approximation.** Moving a photon after it lands changes where power is deposited. Moving a lighting query changes where we evaluate a function. A renderer can trace from the new location and interpolate measurements over the surface without moving energy from one patch to another. In a connected grid, integrate error over physical area. An unweighted average over vertices would give extra influence to regions where the algorithm put more points.

**A better spring solution can produce a worse picture.** A fixed spring objective can favor a broad concentration of points near yesterday’s edge. The next frame needs points on both sides of today’s edge. An optimizer that accurately solves the wrong objective can lag behind a moving shadow. Log spring energy alongside reconstructed error after 5, 40 and 150 steps. If fewer steps win, test whether this comes from a useful prior, overshoot or a mismatch between the two objectives.

**Location information has a price.** A thin shadow can sit between every sample. A lighting-only method cannot tell this case from a uniformly lit surface until it observes the shadow. Test a shadow appearing at an unseen location as well as one moving smoothly. Count scouting queries. A variant with projected caster bounds can be useful in a game, but it must expose those bounds to every competitor and account for computing them.

### Why a tightly clustered grid can lose

Consider a straight, unit-contrast hard shadow in a one-dimensional cross section. Put the predicted edge at zero. Take four fresh measurements at −H, −b, b and H and linearly interpolate. The true edge is at x, with |x| < H. If it falls between two consecutive samples a and c, the area of absolute error is the sum of two triangles,

\[
E(x) = \frac{(x-a)^2 + (c-x)^2}{2(c-a)}.
\]

While the two inner points straddle the edge this becomes b/2 + x²/(2b). Moving the points closer together shortens the ramp. But when the edge exits that pair, interpolation suddenly spans the much wider gap to the outer point. The image can pop even when the sample positions move smoothly.

For an illustrative prediction error uniform on [−s,s], the expected area for b ≥ s is b/2 + s²/(6b). For 0 < b < s, integrating over the inner gap and the two outer gaps gives

\[
\mathbb E[E] = \frac{1}{s}\left(\frac{2b^2}{3}+\frac{(s-b)^3}{3(H-b)}+\frac{(s-b)(H-s)}{2}\right).
\]

| Four samples, s = 0.1 H | Fraction of edges between the inner pair | Expected absolute error area / H |
| --- | ---: | ---: |
| Uniform spacing, b = H/3 | 100% | 0.1717 |
| Inner pair covers prediction uncertainty, b = 0.1 H | 100% | 0.0667 |
| Tighter cluster, b = 0.05 H | 50% | 0.2421 |

These are analytic values for a single edge. The 2D benchmark has corners, penumbrae and changing motion. The example suggests a specific control for a learned placement method. Estimate how far recent edge predictions missed, then spread samples along the edge normal to cover that uncertainty. Check the first frames after direction changes. A network that only increases density at the predicted location can produce a worse picture than uniform spacing.

## Comparison rules

| Method | What the comparison isolates |
| --- | --- |
| Fixed 48 × 48 grid | The value of redistribution over stable coverage |
| Coarse grid followed by local insertion | Whether preserving a connected mesh is worth its constraints |
| Predictive insertion | Whether leading an edge requires learning |
| Sliding grid, 5 / 40 / 150 steps | Sensitivity to solver effort and the target energy |
| Five-step multiscale or predictive classical update | Whether longer-range information or motion alone explains an improvement |
| Learned placement, at most five updates | Whether optimizing final light error helps beyond the classical controls |

1. Charge every current-frame query, including pilots and re-evaluating moved points. For example, a 32 × 32 pilot grid leaves 1,280 queries. If all 2,304 points move after the pilots, evaluating all of them again exceeds the budget. Reuse pilot values only at their measured locations or explicitly reconstruct from the combined sample set. Track old measurements separately.
2. Keep the dense current image on the scoring side during evaluation. Training may use it to compute the final image loss. Supply the same observation history to all methods in each comparison. Test an oracle with free access to current light only as a diagnostic.
3. Score on identical dense receiver coordinates. Report full-image error, error close to reference edges, loss of thin shadows, and frame-to-frame error relative to the reference change. Include stopping, reversal, disappearance, new shadows, soft lighting and unseen silhouettes. Report failures individually.
4. Use identical reconstruction where feasible. A triangle interpolant and a reconstruction that explicitly models edges can differ even for the same samples. Include a fixed-sample reconstruction control. In the sliding grid, check signed triangle area, minimum area, aspect ratio and boundary coverage. A positive but nearly collapsed triangle can still amplify noise.
5. Count search, motion, no-flip checks, interpolation, inference, lighting and any cache repair. Report equal-query and equal-time comparisons separately. Train on different trajectories from those used to decide whether to keep the method. A cheap analytic shadow is a placement test. Its CPU timings cannot predict WebGPU throughput.

**Decision.** Drop this five-step learned variant if it fails to beat both the fixed grid and causal insertion at the same sample budget on held-out motion. Require stable local detail and no invalid triangles. A quality win earns an equal-time comparison against spending the extra milliseconds on more samples. Only a whole-frame shoothouse comparison can support an FPS claim.

### Shared benchmark protocol

The [initial sliding implementation](https://github.com/monstercameron/nept/tree/8ef1f635353e4a80f0904ed71252eac4608c05ad/research/sliding_samples) and [adaptive insertion implementation](https://github.com/monstercameron/nept/tree/ce4c7fe1a1228a333abd92d6b694f5ee7f07ac81/research/sliding_control) define the comparisons before tuning. Both run on the CPU. The [paired runner and stopping rules](https://github.com/monstercameron/nept/tree/ed4ca4a9f608b53fa44b54bcdc3963666c62827c/research/sliding_samples) specify the common scoring resolution and require sliding to beat insertion before proceeding.

The history-only insertion method predicts edge motion from the previous two frames and spreads samples over recent prediction uncertainty. It can submit all queries in one batch, like the sliding grid. Two other controls pay for current pilot samples, with one also rechecking old light. They can require up to 24 dependent query batches. Report the best development-selected causal control and the one-batch comparison separately. Free access to a current image disqualifies a method from ranking.

Both implementations target the same 48-frame sequences. The first eight frames warm up history. Changes such as a reversal or disappearance occur at frame 28. Hold out shape and motion separately and together. Freeze settings after development.

- A single query function records every current-frame light evaluation. The cap resets each frame. A repeated position still costs a query. Methods receive their own previous samples and their ages. Only an unranked oracle can request the dense field.
- Each method returns positions in a unit square, counterclockwise triangles, light values and ages. The scorer linearly interpolates inside triangles. Require full coverage, shared edges without cracks and agreement of fresh values with the measured field.
- The primary error per frame is the sum of absolute differences divided by the sum of reference light on the same dense grid. Average over frames 8–47, then average by scene. Compare methods on the same scenes. Check edge error, newly vacated shadows and temporal lag separately so a bright background cannot hide a local regression.

One limitation of a connected grid is that linear interpolation remains continuous across an edge. Even a well-placed grid produces a ramp at a hard shadow boundary. If both methods struggle there, compare the same sample locations with edge-aware reconstruction before attributing the error to the optimizer.

## Where this could affect the game

The [shell subdivision](../demo/src/range/patches.js) uses a nominal 28 cm spacing on eligible planar quads. It also supplies visible geometry. Moving those mesh vertices directly would tie the test to texture coordinates, visibility and cached ray hits. Keep geometry fixed and put a separate light grid in the surface’s local coordinates for a first 3D test.

- **Test walls and secondary illumination first.** [Vertex lighting](../demo/src/range/range.wgsl) interpolates the solved field. [The estimator](../demo/src/range/transport.wgsl) smooths it over four neighbors. Capture the field before and after that filter to see how much detail survives.
- **Use the bottle on the floor as a control.** Eligible upward-facing receivers already get a [separate camera-space strip visibility ray](../demo/src/range/reflections.wgsl) on a rotating 2 × 2 phase. [The flashlight](../demo/src/range/flashlight.wgsl) traces a separate angular depth map. Neither shadow is limited solely by the spacing of the surface grid.
- **Measure the cost of moving a sample.** The [gather schedule](../demo/src/range/schedule.js) staggers updates over several frames. Each receiver can reuse 12 pairs of indirect hits. A moved origin can make those links stale. A link from another receiver can also point at a sample that moved. Measure both directions of this error. Include a control that leaves positions fixed and spends the same work refreshing stale values.

**Reflections are a separate experiment.** The [current reconstruction](../demo/src/range/reflections.wgsl) uses the visible receiver’s motion to fetch reflection history. The reflected object can move even when the receiver stays still. A useful first comparison would track the reflected hit on a moving object and reject history where it becomes occluded. Measure against extra fresh reflection rays before introducing a learned position update.

## Related work

[Lischinski, Tampieri and Greenberg](https://pages.cs.huji.ac.il/danix-lab/cglab/research/dmesh/) placed mesh boundaries at lighting discontinuities. [Kuznetsov et al.](https://doi.org/10.1111/cgf.13473) trained adaptive sampling jointly with reconstruction. [Bálint et al.](https://balint.io/fssa/) use temporal information and geometry buffers to allocate sparse path-tracing samples. Those precedents cover important parts of the idea. The open question here is whether a connected surface grid can move cheaply enough to preserve sharp lighting across frames while retaining useful transport history.

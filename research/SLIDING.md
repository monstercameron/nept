# Can moving light samples follow a shadow?

26 December 2026 · [Shoothouse measurements](TRANSPORT.md) · [Related photon experiment](PHOTONS.md)

**Question.** Given 2,304 lighting queries per frame, can a connected grid move its samples into better positions than a fixed grid or a method that inserts samples where needed? The objective is a sharper, steadier reconstruction at the same cost. The range still uses fixed surface samples.

The proposal came with a useful warning. Five spring steps reportedly made a moving shadow worse, a long solve helped, and an insertion rule with access to current lighting did slightly better still. We do not have the original scenes, solver or metric. These observations motivate a new test. They are excluded from the measured results.

## Why the problem is interesting

**Positions change the approximation.** Moving a photon after it lands changes where power is deposited. Moving a lighting query changes where we evaluate a function. A renderer can trace from the new location and interpolate measurements over the surface without moving energy from one patch to another. In a connected grid, integrate error over physical area. An unweighted average over vertices would give extra influence to regions where the algorithm put more points.

**A better spring solution can produce a worse picture.** A fixed spring objective can favor a broad concentration of points near yesterday’s edge. The next frame needs points on both sides of today’s edge. An optimizer that accurately solves the wrong objective can lag behind a moving shadow. Log spring energy alongside reconstructed error after 5, 40 and 150 steps. If fewer steps win, test whether this comes from a useful prior, overshoot or a mismatch between the two objectives.

**Location information has a price.** A thin shadow can sit between every sample. A lighting-only method cannot tell this case from a uniformly lit surface until it observes the shadow. Test a shadow appearing at an unseen location as well as one moving smoothly. Count scouting queries. A variant with projected caster bounds can be useful in a game, but it must expose those bounds to every competitor and account for computing them.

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

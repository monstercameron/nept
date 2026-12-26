# Can the released cloth network improve caustics?

26 December 2026 · [Transport studies](SCATTERING.md) · [Photon benchmark design](https://github.com/monstercameron/nept/tree/cb626023f6b58686d32d964941cd70618f9af49f/research/photon_relaxation)

**Decision.** Stop this frozen-weight variant. Keeping the photons at their landing positions gave the best image in all four fresh scenes. The network quickly reduced a spacing penalty, but some of the crowding was the light pattern we needed to preserve. The shoothouse keeps its existing light transport.

## What the frozen network did

The [CPU experiment and report](https://github.com/monstercameron/nept/tree/111b23d020718290b6f77fa77f40553731d6ce82/research/photon_nedo) used the range’s packed cloth weights without retraining. It ran on two wave scenes and two crossing-wave scenes, one frame each, with a fixed photon pattern. All 15 unit tests passed. Each method could choose its iteration count during tuning. Both relaxation methods chose the least movement available.

| Method | Image RMSE / mean brightness ↓ | Fold sharpness ↑ | Peak offset in pixels ↓ |
| --- | ---: | ---: | ---: |
| Original landings | 0.441 | 0.797 | 0.34 |
| Frozen NeDO | 0.463 | 0.778 | 0.35 |
| Classical relaxation | 0.498 | 0.753 | 0.40 |

The [original run](https://github.com/monstercameron/nept/blob/111b23d020718290b6f77fa77f40553731d6ce82/research/photon_nedo/results/first.json) also checked leakage across a boundary where the answer is known. Even with displacement limited by the photon footprint, NeDO moved 3.7% of the light across the edge in the focusing test below and 4.9–5.6% in the two-sided fold. The limit was 0.5%. Classical relaxation leaked similar amounts. Checking the total light in the first quarter alone missed most of this error.

**Why the solver result looks different.** Both methods initially picked settings at the edge of their search ranges. A [wider search after seeing the results](https://github.com/monstercameron/nept/blob/111b23d020718290b6f77fa77f40553731d6ce82/research/photon_nedo/results/followup.json) found that NeDO left 15% less spacing energy after one step and 23% less after four. Classical relaxation caught up by step ten. Several optima still hit the new limits. Rotating the same planar problem changed predicted displacements by 63–95%. The results show some transfer between tasks, with no measured speed or temporal stability benefit.

The [sliding sample experiment](SLIDING.md) changes where the renderer asks for a lighting measurement. That lets it preserve an actual concentration of light while allocating more samples to its boundary.

## A known answer before rendering anything

Draw two uniform numbers u and v between zero and one. Give each sample equal flux. Land it at **(u², v)**. The fraction of all light in the strip from 0 to x is exactly √x. A strip from a to b must therefore receive √b − √a. This is a simplified model of focusing with an analytic reference.

| Region | Correct share of light | Share after uniform spacing |
| --- | ---: | ---: |
| Leftmost 1% | 10% | 1% |
| Leftmost 4% | 20% | 4% |
| Leftmost 25% | 50% | 25% |

These are nested regions. A perfectly uniform result conserves all the light yet loses half the correct energy in the first quarter. Measure signed flux drift at those boundaries before splatting and after reconstruction. Also test uniform landings, where repulsion can help. Use paired draws across methods and repeat with a low-discrepancy pattern.

The same issue appears on real surfaces. A bundle of rays can cover a wide area at the emitter and a tiny one at the receiver. Density rises as the landing area shrinks. At a fold several ray sheets can overlap. A nearest-neighbor search in receiver space alone cannot tell which sheet a point came from. Even the [existing determinant-sign guard](https://github.com/monstercameron/nept/blob/cb626023f6b58686d32d964941cd70618f9af49f/research/photon_relaxation/photon.cpp) only distinguishes opposite orientations. Separate sheets can have the same orientation.

## What is actually transferable?

[Zhou et al., section 5 and figure 29](https://zhoujingyu.com/nedo.pdf#page=12) found behavior consistent with local inverse-curvature scaling, momentum and a global step adjustment. The reported condition number of 709 belongs to one time step of a hanging sheet. In that case the remaining energy gap after 30 steps was 0.0000097 of the initial gap for NeDO and 0.0000080 for preconditioned conjugate gradient. The comparison concerns iterations on that energy. Photon images have a different objective.

The [packed model](../demo/public/range/nedo/manifest.json) has width 96 and one graph block. The [range implementation](../demo/src/range/nedo.wgsl) takes three vectors per vertex. They are the current gradient, the previous gradient and the last applied displacement. It normalizes the gradients using a shared RMS, averages features over neighbors and carries a shared three-component log scale. Feeding it raw landing coordinates would omit the information it was trained to use.

The analogue of inertia is a penalty on displacement from a newly traced landing. Photons have no physical spring forces or frame-to-frame identity. Reuse a previous offset only for a persistent emission sample on the same receiving surface and compatible ray path. Reset at occlusion, disocclusion, path changes and light extinction. Keep this temporal reuse separate from momentum **within** one optimization solve.

### What did the independent transfer study test?

[Liu’s exploratory study](https://github.com/iamGeoWat/nedo-beyond-cloth/blob/9eb739b844471890d80b8021586975fda2b0cc28/paper/main.tex#L138-L177) found that the frozen optimizer struggled on static problems. It also made no progress in ten updates on the lowest-speed [water height field](https://github.com/iamGeoWat/nedo-beyond-cloth/blob/9eb739b844471890d80b8021586975fda2b0cc28/problems.py#L402-L428), even with inertia. On 300 contacting discs it did well at soft and medium stiffness and diverged at high stiffness. The comparison used equal evaluation counts. A photon test must also charge for building the graph and running the network.

The study used the [5 December checkpoint](https://github.com/iamGeoWat/nedo-beyond-cloth/blob/9eb739b844471890d80b8021586975fda2b0cc28/probe.py#L25). The range ships the 8 December checkpoint. The study did not test light transport. A frozen cloth model failing on one scalar problem would still leave open whether a model trained specifically on smoke helps.

For the photon test, run the same planar configuration in different orientations. A large change in projected motion after rotation would expose a dependence on the coordinate axes. Also compare fixed and changing neighbors at the same starting positions. This checks whether a benefit comes from useful contact changes or simply from smoothing nearby features.

### Is conditioning enough to choose the problem?

The [original room solver](solver.py) evaluates the residual b − (I − RF)x. R is diagonal reflectance and F is the patch transport matrix. Flat patches cannot see themselves, so the diagonal of I − RF is one. That makes ordinary diagonal scaling ineffective for this representation. It does not imply uniform curvature for other losses. For a squared residual, the Hessian is proportional to AᵀA with A = I − RF. Its diagonal contains squared column norms.

For example, two patches that see only one another with equal reflectance r give a symmetric matrix with ones on the diagonal and −r off diagonal. Its condition number is (1 + r)/(1 − r). Raising r from 0.5 to 0.99 raises that number from 3 to 199 while the diagonal stays fixed. A condition number needs a named operator, scaling, norm and scene. The proposed room and fog ranges remain unverified here.

The [conditioning audit](https://github.com/monstercameron/nept/blob/7166fe27b72ce2695227eb32b876cc9bc5005472/research/transport_controls/nedo-transfer-audit.md) gives a second explanation for the room results. With symmetric F and positive reflectances, the corresponding energy has Hessian R⁻¹ − F. Dividing its negative gradient by the diagonal gives exactly the bounce residual used by the original solver. A plain bounce already performs that local scaling. The sampled matrix can deviate from symmetry, so check reciprocity before applying this energy interpretation to actual measurements.

In the original rooms, [ray hits were precomputed](rooms.py) and a dense gather or sampled lookup could evaluate the residual. The cost changes when geometry must be retraced. In smoke, a steady equation still allows an effective warm start across frames. The [flash test](SCATTERING.md#what-happens-when-a-flash-cuts-out) shows why the simple source-scaled start belongs in the comparison.

## A fair transfer test

1. **Fix the objective.** For a clean solver comparison, freeze a symmetric neighborhood and radii during a step. Penalize displacement from the landing and overlapping pairs using a squared positive-part penalty. For two points a distance d apart with desired separation h, the pair cost is ½ max(0, h − d)². Its force vanishes beyond h. Changing the neighbors or radii changes the objective. Report such changes explicitly.
2. **Compare directions.** Give the frozen network and a classical update identical gradients, start, geometry, projection and motion limits. Record the fraction of downhill proposals before safeguards, realized energy decrease after projection and how often motion is clipped. Include a zero-motion baseline. Test rotations and scale changes because the checkpoint learned three-dimensional motion in particular units.
3. **Compare images.** Use the analytic strip test and the existing moving-water scenes with separate tuning and confirmation sequences. Score brightness, peak displacement, fold width, local flux and temporal error against reference images. Require image improvement even when the optimizer lowers its own objective.
4. **Compare cost.** Give the cheapest competitor enough extra photons to fill the same measured time. Include tracing, building neighbors, inference, rejected steps and reconstruction. Test stretched photon footprints as a strong control. Keep CPU and GPU measurements separate. A CPU transfer check cannot establish browser FPS.

## Where it fits in the shoothouse

[The live bounce pass](../demo/src/range/returns.wgsl) samples 128 deterministic directions per active source. Each receiver considers 16 first-hit samples per source and traces one visibility ray for the selected candidate if it has support. The selected location, normal, reflected color, sampling weight and footprint are tied to the original ray. Moving a hit without recomputing these values can transfer light through an edge or across materials. This pass does not trace a refractive path through a bottle.

For flash bounce, first compare increasing the number of **receiver candidates** with increasing the number of **source rays**. They address different sampling errors. For glass, add and validate the actual refractive path before testing a density estimator in the range. The water experiment isolates that estimator today.

## Prior work

- [Spencer and Jones, Progressive Photon Relaxation (2013)](https://doi.org/10.1145/2421636.2421643) studied photon displacement for density estimation.
- [Spencer and Jones, Photon Parameterisation (2013)](https://doi.org/10.1111/cgf.12028) addressed overlapping caustics.
- [Frisvad et al., Photon Differential Splatting (2014)](https://doi.org/10.1111/cgf.12347) used anisotropic footprints.
- [Benoist et al., Neural Progressive Photon Mapping (2026)](https://justinbenoist.github.io/publications/nppm.html) learned reconstruction kernels. The frozen cloth optimizer is a transfer hypothesis. No claim of novelty follows from this short review.

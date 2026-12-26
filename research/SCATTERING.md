# Where could learned light transport steps save time?

26 December 2026 · Research questions and experiment plan · [Measured shoothouse results](TRANSPORT.md)

A learned update earns a place only when the complete method reaches comparable image quality sooner on unseen inputs. Count setup, network evaluation, neighborhood construction, reconstruction and fallback work. Separate CPU and GPU results. The following are proposed studies. No prototype speedup or novelty is claimed.

**What transfers from cloth?** [Zhou et al., Neural Deformable Optimizer](https://arxiv.org/abs/2612.31513) report a roughly 100-fold lower cloth solver residual than VBD at the same wall time. The test here borrows their idea of a shared update with short history. The cloth result measures a particular residual. It gives no numerical prediction for frame rate or image error in a lighting solver.

## 1. Multiple scattering inside moving smoke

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

**Why start here.** The range already computes [ceiling light shafts and distance haze](../demo/src/range/range.wgsl). Its [smoke shader](../demo/src/range/transients.wgsl) samples the irradiance buffer behind the particle and adds local transient lights at the particle center. This can make a smoke puff change color when the camera moves past a bright surface. A world-space volume could reduce that dependency and carry light into the interior of a plume. Test that prediction by changing only the background behind a fixed plume.

**What to solve.** For fixed optical properties, the underlying radiative transfer equation is linear in radiance. Flux-limited diffusion (FLD) introduces a nonlinear approximation by adjusting the diffusion coefficient with the local field and its gradient. It loses directional information. Keep the narrow flashlight beam and single scattering on a directional path. Use FLD for diffuse multiple scattering where a cloud is optically thick enough to warrant it. Do not assume a training energy exists. A smaller equation residual can still give a worse picture.

- The test volume spans 12 × 4 × 24 metres with 48 × 16 × 96 cells, or 73,728 unknowns per scalar channel. Each cell is 25 cm across. Check a denser local grid around the plume before drawing conclusions about small muzzle puffs.
- Compare relaxed red-black iterations, nonlinear multigrid using the full approximation scheme, and a shared cell update conditioned on current and previous residuals and the previous step. Include a tuned constant update. Use the same discretization and boundary conditions. Check that empty air and an extinguished source cannot create light.
- Separate **solver error** against the converged discrete FLD solution from **image error** against an independently integrated volumetric reference. Compare single scattering alone, especially through thin haze. Check for light leaks across walls, camera-dependent color, lag after a flash and missing bright features.
- Split by plume and source trajectory. Test dense clouds, sparse haze, sharp transitions, a source switching off and a previously empty region filling with smoke. Report cold and warm starts and time to matched error. Drop the learned update if it loses to multigrid. If the converged approximation makes the image worse, reconsider the approximation itself.

**Evidence.** [Koerner et al. (2014), sections 6–7](https://arxiv.org/pdf/1403.8105#page=9) measured the full pipeline including source generation and ray marching. Their fluid example took 0.7 seconds on a GTX TITAN. They suggested nonlinear multigrid. [Song, Liu and Zhang (2026), sections 4–5](https://arxiv.org/pdf/2604.23265#page=16) tested learned preconditioning of a different transport discretization on a 32 × 32 domain with four discrete directions. Figure 5 shows roughly an order of magnitude fewer GMRES iterations than block Jacobi in the diffusion regime. The paper reports poor generalization in transport and interface regimes. That figure cannot predict 3D FLD frame time. [Deep Scattering (2017)](https://arxiv.org/abs/1709.05418) already demonstrated learned prediction of cloud radiance.

## 2. Robust reconstruction from image gradients

[Initial implementation and test plan](https://github.com/monstercameron/nept/tree/463b8359157a9bbf1cda9887b91420e5e3e3d670/research/gradient/l1) · Untimed at this checkpoint. Give the faster solver any spare time for additional light samples. Compare the resulting images as well as convergence to each solver’s objective.

**Timing boundary.** The initial [benchmark](https://github.com/monstercameron/nept/blob/463b8359157a9bbf1cda9887b91420e5e3e3d670/research/gradient/l1/race.py) adds GPU sampling and reconstruction times. It builds variance weights on the CPU and uploads them outside that measurement. Include those costs before drawing conclusions about end-to-end speed, especially when comparing fixed and variance weights.

The [earlier weighted L2 study](https://github.com/monstercameron/nept/tree/research/opus-gradient/research/gradient) found that the network was never fastest in eight tests. L1 penalizes large gradient errors less aggressively than squared error, so it may handle rare bright outliers differently.

[Wang et al. (2026), page 8](https://projects.shuangz.com/ReSTIR-GDPT-eg26/ReSTIR-GDPT-eg26.pdf#page=8) report 300 ms for L1 reconstruction and 11 ms for L2 at 1080p on an RTX 5090. Their equal-time comparison against the primal baseline charges L2 timing. [Josse et al. (2025)](https://joeylitalien.com/publications/ank) also studied learned kernels for gradient rendering. Test robust primal-dual or reweighted multigrid methods against variance-weighted L2 at equal total time. Inspect isolated fireflies, thin bright lines and temporal lag. Only pursue a learned step if the robust objective produces a visible advantage.

## 3. Moving photons to reduce noise in caustics

[Initial implementation and test plan](https://github.com/monstercameron/nept/tree/cb626023f6b58686d32d964941cd70618f9af49f/research/photon_relaxation) · Untimed at this checkpoint. The study reserves independent sequences for final confirmation. Charging multiple relaxation steps as one is a hypothetical screening test only. All timing claims must include the actual work.

[Spencer and Jones (2013)](https://doi.org/10.1145/2421636.2421643) already move photons to improve density estimates. [Benoist et al. (2026)](https://justinbenoist.github.io/publications/nppm.html) learn progressive photon reconstruction. Here the question is whether learned displacements preserve a narrow moving band of focused light at lower cost than tuned relaxation or direct density estimation. Compare equal photon budgets and include neighbor search. Measure integrated flux, peak position, width, contrast and time stability. Reject smoother results if they widen or displace the caustic.

## 4. Defer learned path guiding

[Derevyannykh](https://arxiv.org/abs/2112.09728) reports eight parameters per pixel and less than 1.5 ms for guiding at 1080p on an RTX 2070. That is a useful baseline for a path tracer. The range gathers diffuse links at surface vertices and reuses them, so a screen-space guide is not a direct replacement. First demonstrate that guiding those particular rays saves more time than storing, updating and sampling the guide.

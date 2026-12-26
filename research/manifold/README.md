# Learned updates for specular light paths

**Status: code complete, held-out results pending.** No network has been trained or timed yet.

**Question.** A path that reflects or refracts at smooth surfaces must satisfy the law of reflection or Snell's law at every vertex. Newton's method finds such paths by sliding the vertices along the surfaces. Can a small network, shared by all vertices and trained only on the remaining error, replace those steps or give Newton a better start?

## What is compared

The unknowns are two surface coordinates per vertex. By Fermat's principle, the gradient of optical path length `L` is zero exactly at a specular path. The energy is `E = 1/2 |dL/du|^2`.

| Arm | Description |
|---|---|
| SMS defaults | Newton with the angle-difference constraint, at most 20 iterations, tolerance 1e-5. The step is halved when it leaves the surface. Settings follow the [published source](https://github.com/tizian/specular-manifold-sampling). |
| Classical | Newton, Newton with backtracking on `E`, and Levenberg-Marquardt. Constraint, iteration limit, step cap, start and screening are tuned per scene. |
| Learned `seed`, `local` | One displacement before the classical solver, with and without residuals from eight nearby surface points. |
| Learned `step` | Up to three learned displacements, then the classical solver. |
| `grad` | [NeDO](https://arxiv.org/abs/2612.31513v2)-style control that sees residuals and history only. It is compared per iteration, not timed. |

Learned displacements that do not lower `E` are rejected. The strong classical start is the path through the smooth surfaces without ripples, plus random jitter. For moving lights it is last frame's path.

## Rules fixed before the results

- Tuning, training and test problems use different surfaces and endpoints. Learned and classical arms are tuned on the same problems. The `choppy` and `hammered` surfaces are never trained on.
- A path counts only if Snell's law or the law of reflection holds within 1e-6 rad, it is on the right branch, and every segment stays in its medium. A separate ray tracer that shares no code with the solvers checks this in the tests.
- **Convergence** is the share of starts that end on a valid path and the time per valid path. **Discovery** is the time until an expected 90% of all known paths are found. They are reported separately.
- A learned arm is useful only if it reaches the same discovery level in less time than the fastest tuned classical arm, including network cost, on held-out surfaces. Each learned arm is also run from the same starts without its network, so a gain from the starts is not credited to the network.

## Limits known in advance

- Surfaces are analytic height fields. Points stay on them without a reprojection ray, and one evaluation costs far less than a ray cast plus texture lookups in a renderer. The benchmark therefore also reports the evaluation cost at which a slower arm would break even.
- The reference is the union of paths found by many random starts. It can miss paths that are very hard to find.
- Finding paths is not rendering. An unbiased image also needs the probability of finding each path, which [SMS](https://rgl.epfl.ch/publications/Zeltner2020Specular) estimates with repeated random trials. A network that changes the starts changes that probability. Nothing here measures image error or frame rate.

## Related work

- [Specular Manifold Sampling](https://rgl.epfl.ch/publications/Zeltner2020Specular) (Zeltner et al. 2020) is the solver baseline.
- [Manifold Path Guiding](https://arxiv.org/abs/2311.12818) (Fan et al. 2023) learns where to start from earlier paths, without a neural network.
- [ART-MPG](https://arxiv.org/abs/2610.29049) (Zhao et al. 2026) trains a neural start distribution per scene from solved paths. It is compared at equal samples, not equal time.
- [Specular Polynomials](https://arxiv.org/abs/2405.13409) finds paths deterministically on triangle meshes. It is not implemented here.

## Run

Needs an ARM64 or x64 `clang++` (set `CXX` if it is not in the default LLVM folder), PyTorch and NumPy.

```powershell
python research/manifold/slot.py 10
```

This runs tests, tuning, training and benchmarks in order for at most ten minutes. Run it again to continue.

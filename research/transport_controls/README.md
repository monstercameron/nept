# Can a learned scheduler save a diffuse transport pass?

On 32 validation rooms with a reused lighting estimate, a variance rule reduced
the relative error of the lighting **update** from 2.373% to 0.472% when
evaluating detail at one eighth of the receiving cells. Knowing the converged
answer and picking the best one eighth would reduce this to 0.453%.
This makes reconstructing missing detail a more promising research target
than fine-tuning a ranking network for this particular decision.

These are CPU diagnostics on the same fixed rays. They measure how well
different updates approximate a converged correction. They give no estimate
of browser FPS, full-frame image quality or savings on hardware.

## Related measurement

[Adding fixture responses in the shoothouse](range-closure.md) tests whether fixed response tables can replace recomputing bounced light when ceiling circuits switch.

## Experiment

We used the patch solver's 32 validation rooms, seeds 900000 through 900031.
Each 9 × 9 face cell has four subpatches. Each subpatch uses 4,096 rays.
There are two lighting cases per room per initialization mode, a total of
192 cases. The reused and extrapolated states come from partially solved
earlier lamp positions. No network was fit in this experiment.

For a transport matrix F, reflectance R and initial equation residual r, the
converged lighting change solves x = r + R F x. The reference uses fixed-point
iteration to a relative step tolerance of eight machine epsilons per case.
M averages four patches, P lifts cell values, and Q removes their mean.
Reflectance is constant within each cell. The cache has two useful tables,
H = F P and D = M F. We compute them separately because the sampled operator
is asymmetric.

1. Solve (I − M R H) c = M r for a coarse correction. Form the remaining
   detail d = r − P c + R H c. Its cell means are zero up to roundoff.
2. The base update is P c + d. Add an all-bounce coarse correction by solving
   the same cell system with right-hand side R_cell D d. This is the means row.
3. For selected cells, add the zero-mean fine transport Q R F d. In the
   diagnostic the whole product is computed once and masked. All physical
   scores are computed before that product. A deployable implementation
   would gather only the selected rows and must account for table storage,
   memory traffic, sorting and dynamic geometry updates.
4. Use one selection mask per RGB state. The variance score sums, over receiver
   patches and channels, the product of reflectance and predicted incoming
   variance. Each source contributes its mean squared detail times the sum
   of squared weights after subtracting the within-source-cell mean weight.
   This treats source detail as isotropic within its zero-mean subspace.
5. Compare two hindsight selectors. The detail oracle ranks cells by their
   true squared fine transport. The error oracle ranks by the decrease in
   squared error against the converged correction, optimal for the fixed
   number of cells and these fixed alternatives. It provides a bound only
   for this choice of masks and correction formula.

## Results

Mean per-state relative Euclidean error in the RGB update, in percent.
All patches receive equal area weight. Lower is better. No display clamp,
exposure curve, independent path-traced reference or timing is involved.

| Update | Cold | Reuse | Extrapolate |
|---|---:|---:|---:|
| Base | 1.0398 | 2.3730 | 2.7779 |
| Means | 0.6378 | 1.6893 | 1.9418 |
| Local detail magnitude, 1/8 | 0.4178 | 0.7703 | 0.9610 |
| Variance, 1/8 | 0.1837 | 0.4721 | 0.7051 |
| Detail oracle, 1/8 | 0.1789 | 0.4567 | 0.6868 |
| Error oracle, 1/8 | 0.1767 | 0.4527 | 0.6774 |
| Variance, 1/4 | 0.1509 | 0.3835 | 0.5521 |
| Error oracle, 1/4 | 0.1453 | 0.3694 | 0.5318 |
| Full detail | 0.1263 | 0.3128 | 0.4499 |

The machine-readable [results](validation.json) include the 90th percentile.
A low error relative to the update can still miss perceptually important
locations. This diagnostic omits the exact-3 step, feasibility guard, and
camera mask used in other experiments. Recheck on a larger held-out doorway
with a moving light and a jump before drawing conclusions about render cost.

## Reproduction

Use the research Python environment with PyTorch. Run from the repository root.
The synthetic unit tests run without a cache.

```sh
python -m unittest discover -s research/transport_controls -v
python research/transport_controls/partial.py ../NePT-PatchSolver/research/patch_solver/cache/rooms_2
```

To regenerate the input on a CUDA machine, run
`python make_rooms.py 0 1` in the patch_solver directory of the
`research/opus-patch-solver` worktree. Only its validation seeds are read.
Large input tensors stay local. The CPU diagnostic used PyTorch 2.15.0.

## Related light transport research

- Hanrahan, Salzman and Aupperle introduced adaptive interactions and multigrid
  acceleration for radiosity. [A Rapid Hierarchical Radiosity Algorithm](https://lightfield.stanford.edu/papers/rad/)
- Gortler and colleagues developed a multiresolution basis for radiosity.
  [Wavelet Radiosity](https://graphics.stanford.edu/papers/wavrad/)
- Separating an inexpensive estimate from a residual has also been used for
  stochastic global illumination. [Neural Two-Level Monte Carlo Real-Time Rendering](https://arxiv.org/abs/2412.04634)
  This experiment deterministically skips some detail, which introduces bias.
- Time-varying radiosity can guide sample placement when lights or geometry
  change. [Adaptive Dynamic Global Illumination](https://arxiv.org/abs/2301.05125)

## Doorway image checks

[doorway.py](doorway.py) measures front and rear room error separately using
the camera hit positions. It excludes the ceiling, partition and opening.
Supply the reflected light prediction and converged solution to one
`Doorway(case)` instance per method. After each untimed frame call
`measure(i, y, ref, pt[1] if pt else None)`. The optional last argument
contains independent path-traced linear RGB. The returned values distinguish
the error against fixed rays from the error of the discretization itself.

Positive luminance bias means excess light. The temporal metric is the RMS
change in signed luminance error between adjacent frames. It removes true
lighting changes using the reference, and is omitted across skipped frames.
The display metrics use the renderer's tone curve and 8-bit rounding.
A completely black reference retains absolute measurements and has no
relative percentage. Never use reference images or masks as solver inputs.

See [moving geometry](MOVING.md) for the separate rail experiment.

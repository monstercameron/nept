# Multiple scattering in moving smoke with flux-limited diffusion

**Question.** How fast can multiply scattered light in a moving plume reach a fixed error on a 48 x 16 x 96 grid, does a
small learned start value help after its own cost, and how close is the converged answer to real transport?

**Answer.**

- **Use old light, rescaled by the change in total source, then relax.** This takes 0.47-0.79 ms per frame for 5%
  worst-frame error in the smoke on five of six unseen scenes, and 2.52 ms when a flash switches off.
- **The learned start is a no-go.** With relaxation it was slower than the cheaper of plain and rescaled history in every
  case. With multigrid its best gain was 0.02 ms, which is timing noise.
- **Multigrid is for cold starts and sudden changes.** One V-cycle costs about 2 ms here, mostly kernel launches.
- **The diffusion model is the limit.** Its converged images are 8-23% off path tracing. A solver error of a few percent
  does not show.

These are solve times on one GPU in one implementation. Direct-light baking is not included and was not timed. Nothing
here predicts the cost in WebGPU, and the game was not touched.

## Results

NVIDIA RTX Spark N1X, PyTorch 2.15.0+cu135, compiled float32 kernels. Times are medians in ms for a whole frame with
the number of sweeps or cycles in parentheses. Errors are the worst of 15 moving frames, against float64 references.

**Light scattered by smoke, 5% / 1% error.** This is what the image sees.

| Scene | Relaxation, plain history | Relaxation, **rescaled** | Relaxation, learned | FAS, plain | Frozen-D V-cycle, plain |
|---|---:|---:|---:|---:|---:|
| thick | 0.68 (8) / 1.32 (16) | 0.79 (8) / **1.04** (12) | 1.40 (8) / 1.53 (16) | 2.40 (1) / 4.53 (2) | 2.20 (1) / 3.75 (2) |
| thin | 0.65 (8) / 3.92 (48) | **0.51** (4) / **1.27** (12) | 1.10 (8) / 4.49 (48) | 2.12 (1) / 2.12 (1) | 1.87 (1) / 3.57 (2) |
| transition | 1.74 (24) / 3.23 (48) | **0.73** (8) / **1.73** (24) | 2.36 (24) / 3.92 (48) | 2.16 (1) / 4.44 (2) | 2.12 (1) / 6.66 (3) |
| flash off | 19.09 (256) / fails, 3.7% | **2.52** (32) / **3.67** (48) | 19.80 (256) / fails, 3.0% | 6.66 (3) / 9.02 (4) | 5.98 (3) / 12.01 (6) |
| jet, new shape | **0.44** (4) / **0.70** (8) | 0.49 (4) / 0.80 (8) | 0.80 (4) / 1.06 (8) | 2.25 (1) / 2.25 (1) | 1.94 (1) / 4.24 (2) |
| sharp interface | **0.44** (4) / **0.64** (8) | 0.47 (4) / 0.76 (8) | 0.77 (4) / 1.04 (8) | 2.02 (1) / fails, 2.1% | 1.84 (1) / 1.84 (1) |

**Fluence in the whole volume, clear air included, 5% / 1% error.** Much harder, and hidden by the table above.

| Scene | Relaxation, plain | Relaxation, rescaled | FAS, plain | Frozen-D V-cycle, plain |
|---|---:|---:|---:|---:|
| thick | 0.68 / 6.95 | 0.79 / 4.56 | 2.40 / 4.53 | 2.20 / 3.75 |
| thin | 2.42 / fails, 1.2% | 0.51 / 2.11 | 2.12 / 4.21 | 1.87 / 3.57 |
| transition | 6.91 / fails, 1.8% | 0.94 / 3.74 | 2.16 / 6.46 | 2.12 / 6.66 |
| flash off | fails, 35% | 18.84 / fails, 4.4% | 6.66 / 14.21 | 8.20 / 12.01 |
| jet | 0.44 / 1.85 | 0.49 / 2.36 | 2.25 / fails, 1.1% | 1.94 / 4.24 |
| sharp | 0.44 / 2.18 | 0.47 / 0.76 | 2.02 / fails, 2.4% | 1.84 / 1.84 |

"Fails" gives the best error reached, with up to 256 sweeps or 8 cycles for warm starts.

**Cold starts** to 5% in smoke: FAS 6.9-13.4 ms, frozen-D 10.8-15.7 ms, relaxation 6.1-77 ms.

### Why the learned start fails

A shared network of 513 weights reads local and restricted residuals, source and density changes and history. It runs in
one kernel. Its start is used only if the squared residual is smaller than that of the old light.

- On validation scenes it cut the training loss from 0.92 to 0.17. On unseen thin, transition and jet scenes, the
  residual check rejected **every** correction at the budgets inspected (4 and 8 sweeps, 1 V-cycle).
- It was accepted in a third to a half of the flash-off frames and did lower their error, but rescaling with one global
  number did better over the sequence at a fraction of the cost.
- Features, network and check add roughly 0.3-0.4 ms, about as much as five sweeps.
- A smaller residual is not a smaller error, so the check may also reject useful corrections. That was not separated.

One small network, one loss and two seeds were tried. This rules out this design, not every learned FLD solver.

### Real accuracy, against path tracing

Image error in % with 2,048 paths per pixel. Noise is included in every column, so thin smoke is barely resolved.

| Scene, frame | Light from orders 2+ | Path noise | Single only | Converged FLD | Rescaled, 8 sweeps | Rescaled, 24 sweeps |
|---|---:|---:|---:|---:|---:|---:|
| thick, 8 | 59 | 2.1 | 53.3 | 21.5 | 21.3 | 21.3 |
| thin, 8 | 20 | 7.7 | 16.4 | 9.2 | 9.2 | 9.2 |
| transition, 8 | 65 | 9.8 | 63.9 | 14.0 | 13.8 | 13.9 |
| transition, 15 | 20 | 6.3 | 15.1 | 7.6 | 7.5 | 7.6 |
| flash off, 8 (first dark frame) | 52 | 3.0 | 41.5 | 12.9 | **19.0** | 12.8 |
| flash off, 15 | 69 | 6.0 | 69.4 | 8.7 | 8.7 | 8.7 |
| jet, 8 | 57 | 1.8 | 56.4 | 21.8 | 21.8 | 21.8 |
| sharp, 8 | 77 | 11.4 | 73.4 | 20.3 | 20.2 | 20.3 |

Eight sweeps take 0.73-0.80 ms and 24 take 1.68-2.11 ms. A fixed 8 with 24 after a lamp jump would fit these data. That
rule was read off the held-out scenes, so it needs a fresh test.

### When single scattering is enough

One unseen plume scaled from clear to dense, albedo 0.96, viewed across the hall. Mean optical depth is over the pixels
with smoke.

| Mean optical depth | Light missing without orders 2+ | Path noise | Single-only error | FLD error |
|---:|---:|---:|---:|---:|
| 0.14 | 6% | 10.1 | 10.8 | 10.0 |
| 0.28 | 11% | 7.4 | 10.5 | 7.6 |
| 0.71 | 22% | 5.9 | 17.4 | 8.7 |
| 1.4 | 34% | 3.9 | 25.6 | 10.4 |
| 2.8 | 46% | 3.7 | 35.4 | 13.0 |
| 7.1 | 60% | 2.9 | 48.2 | 14.6 |
| 14 | 68% | 3.4 | 59.7 | 14.2 |
| 28 | 78% | 3.3 | 72.2 | 8.6 |

Below a mean depth of about 0.15, dropping multiple scattering loses about 6% of the light and FLD's advantage is
within the noise. Above about 0.3 FLD is clearly better. The limit depends on albedo, and only one was tried.

## Correctness

- All 12 tests pass on the final code: limiter bounds, power balance, the classical point source, compiled against
  PyTorch operator, nonnegative and finite fields up to 100/m extinction, exact darkness without a source, and single
  scattering against the path tracer. No run on held-out scenes gave a negative or non-finite value.
- **References:** relative residual at most 1e-6, confirmed by a separate PyTorch operator. A doubled start returns to
  the same field within 7e-7. Relaxation from below agrees within 0.07% in smoke, but only within 0.1-2.6% over the whole
  volume, because it stalls in clear air.
- **Not every start works.** From a uniform field 10 times too bright, relaxation did not converge in 20,000 sweeps on
  any scene, and frozen-D multigrid not in 512 cycles on five of six. A single solution from every start is not claimed.
- **FAS stalls** in a limit cycle. On single training frames it stopped at residuals of 5e-5 to 1e-2. The frozen-D cycle keeps
  converging, which is why it makes the references.
- **Over-relaxation needs care.** The tuned factor is 1.8 for warm starts and 1.4 for cold ones. At 1.9 the error no
  longer falls steadily.
- **Classical diffusion** was computed too, but its solves stopped at residuals of 0.006-0.1. Those columns in the JSON
  files are not converged and are not used here.

## What changed during the study

- The first version in eager PyTorch took 100-300 ms per V-cycle, almost all launch overhead. The stencils were rewritten
  as compiled kernels before any held-out run.
- The relaxation factor was tuned on a grid up to 1.2 at first. Widening it to 1.9 made the classical baseline about
  five times faster at 5% on training scenes, and changed the winner.
- The network was trained twice. The first loss was dominated by flash-off frames, seen on validation scenes only. The
  committed `model.json` comes from the second loss, in the same process as `solve.json`. The first was never run on
  held-out scenes.
- Baselines were run on the held-out scenes once before the learned start was trained. Neither the network nor any
  setting was changed because of them.

## Prior work

The novelty of a learned FLD solver is **not** claimed. What was found on 2026-12-26:

| Work | What it does | Relation |
|---|---|---|
| [Koerner et al. 2014](https://arxiv.org/abs/1403.8105) | FLD for rendering. Red/black Gauss-Seidel with SOR, solved at quarter resolution, checked against path tracing. Names nonlinear multigrid as future work | Baseline here |
| [Koerner et al. 2018](https://arxiv.org/abs/1807.00410) | P_N method for rendering, compared with FLD. Calls the FLD closure ad hoc | Limits of the model |
| [Stals 2003](https://etna.ricam.oeaw.ac.at/vol.15.2003/pp78-93.dir/pp78-93.pdf) | Inexact Newton-multigrid against FAS for radiation diffusion. **Newton-multigrid was faster**, because FAS evaluates the diffusivity many times | Why a lagged-coefficient multigrid is also tested |
| [Farmer et al. 2024](https://arxiv.org/abs/2405.04003) | Fourier neural operator corrects an analytic Marshak wave toward the numerical **flux-limited diffusion** solution | Closest learned FLD work found. A 1D surrogate, not a start value inside a solver |
| [Song et al. 2026](https://arxiv.org/abs/2604.23265) | Learned multigrid (MgNet) as a GMRES preconditioner for a 2D discrete transport equation, 32 x 32 cells and 4 directions. The claimed 10x is an **iteration count** against block Jacobi (Figure 5, roughly 120 to 12), not time | Learned multigrid for radiation exists. Not 3D, not FLD |
| [NOWS 2025](https://arxiv.org/abs/2511.02481) | Neural operators supply warm starts for Krylov solvers | The learned start value idea is known |
| [Learned smoothers 2021](https://arxiv.org/abs/2102.12071) | Neural multigrid smoothers for linear variable-coefficient diffusion | Related |
| [MRPNN 2023](https://sites.cs.ucsb.edu/~lingqi/publications/paper_mrpnn.pdf), [six-way lightmaps 2026](https://arxiv.org/abs/2604.03748) | Networks predict multiple scattering directly, the second for real-time smoke | Rivals that skip the solve |

Depth of reading: the 2014 paper's method in full; Stals' conclusion; abstracts or introductions for the rest, and only
search summaries for NOWS, the learned smoothers, MRPNN and six-way lightmaps. arXiv metadata searches for "flux-limited
diffusion" with "neural" or "machine learning" returned zero entries, yet the 2024 paper above exists. An empty search is
therefore weak evidence. No learned start value for a 3D FLD solve was found, which does not show that none exists.
Speedups in the table are the authors' and do not carry over. The 2014 paper's 0.7 s for its fluid scene (Figure 9)
includes ray marching and source generation, not the solve alone.

## Model

Steady, one wavelength, isotropic scattering. For the fluence `phi` of light scattered **at least once**:

    -div(D grad phi) + sigma_a phi = q,   D = lambda(R)/sigma_t,   R = |grad phi| / (sigma_t phi)
    q = sigma_s * direct fluence

- **Three separate parts.** Direct light is ray marched from each lamp and keeps its direction. Single scattering is
  integrated along the view ray from that direct light. Only `sigma_s phi / 4 pi`, orders two and up, comes from FLD.
- **Grid** 48 x 16 x 96 cubic cells of 0.25 m, so 12 x 4 x 24 m. The size is a choice, not measured from the game hall.
- **Limiter** Levermore-Pomraning. `lambda = 1/3` gives classical diffusion for comparison.
- **Walls** let light out and send none back: outward flux `phi/2` at the wall (Marshak condition), with a half cell of
  medium in series. An optional wall albedo uses the same formula. The 2014 paper sets `phi` to about 0 instead. This one
  matches the black box used by the path tracer and holds at every grid level in physical units.
- **Air** has an extinction floor of 0.001 / 24 m, the paper's tolerance.
- **No energy is assumed.** The flux-limited operator is not treated as the gradient of a functional. There are no line
  searches on an energy and no such training loss. Agreement of solves from low and high starts is checked, not assumed.
- The steady equation has no memory. Light that is switched off must vanish at once, so old values are only a start.

## Methods

All use the same fine operator, compiled in [fld.cu](fld.cu) and checked against [fld.py](fld.py).

| Name | Method |
|---|---|
| `rb` | Red/black relaxation with over-relaxation. Each color refreshes its own `D`, as in the 2014 paper |
| `fas` | V-cycle of the full approximation scheme with the same smoother and rediscretized coarse levels down to 3 x 1 x 6 |
| `picard` | Same V-cycle with `D` frozen on all levels during a cycle |

Starts: `cold` is a small constant. `warm` is the method's own last frame. `scaled` multiplies it by the change in total
source. `learned` applies the shared network, a bounded log factor that keeps values positive, or falls
back to plain history. It changes the start only, never the equation.

## Protocol

1. **Tune** relaxation factors and sweep counts on training scenes for every method, not only for ours.
2. **Train** on training scenes with references from the same operator. Choose the seed on validation scenes.
3. **Solve** the held-out scenes: `thick`, `thin`, `transition`, `flash_off`, `jet` (a plume shape missing from training)
   and `sharp` (a moving dense block with one-cell edges and a clear channel). Seeds are disjoint. 16 frames at 30 Hz.
4. **Render** against volumetric path tracing with the same density interpolation, direct light and walls.
5. **Fallback**: scale one plume from clear to dense and record when single scattering suffices.

**Reported errors.** Solver error is `sigma_s phi` against the converged float64 solution of the same operator.
Model error is the image against path tracing, with the noise measured from two independent halves. A solver error far
below the model error buys nothing visible, so the time at 5% solver error matters as much as the time at 1%.

**Time.** Whole frames with a device wait at the end, including network features, inference and the residual guard.
Light baking is shared by all methods, not included and not timed. Error targets use the worst frame after the first. The iteration count is
picked with knowledge of the reference, equally for all methods.

**Limits.** Ratios between methods hold for this implementation and device only. Coarse grids pay launch overhead, not
arithmetic. CPU timings were not taken and would say nothing about a GPU.

**Stop rules.** Drop the network if `scaled` or plain `warm` reaches the same worst-frame error in the same time. Drop FLD
for a density range if single scattering is within the path tracing error target there, or if FLD is no closer to the
path-traced image than single scattering.

## Running

From this folder, with the environment in `research/README.md`:

```powershell
python -m unittest test_fld
python bench.py tune
python bench.py train
python bench.py solve
python bench.py render
python bench.py fallback
```

Each step after the tests writes one JSON file to [results](results). `report.py` prints the equal-error table and
`probe.py` the residual history of single frames.

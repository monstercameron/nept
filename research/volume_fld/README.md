# Multiple scattering in moving smoke with flux-limited diffusion

**Status: UNTESTED.** Design, solver, training and benchmark code only. Nothing in this folder has been executed, not
even imported. There are no results, and no speed or quality claim is made. The runs wait for the shared experiment slot.

## Question

How fast can the multiply scattered light in a moving plume be brought to a fixed error on a small grid, and does a
small learned start value save time after its own cost is counted? Separately: how close is the converged diffusion
answer to real transport, and when is single scattering alone enough?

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

All use the operator in [fld.py](fld.py) on the fine grid and stop at the same fixed point.

| Name | Method |
|---|---|
| `rb` | Red/black relaxation with over-relaxation, coefficients refreshed for each color, as in the 2014 paper |
| `fas` | V-cycle of the full approximation scheme with the same smoother and rediscretized coarse levels down to 3 x 1 x 6 |
| `picard` | Same V-cycle with `D` frozen on all levels during a cycle |

Starts: `cold` is a small constant. `warm` is the method's own last frame. `scaled` multiplies it by the change in total
source. `learned` applies a shared per-cell network (about 1,000 weights) that sees local and restricted residuals, source
and density changes and the last increment. It outputs a bounded log factor, so values stay positive. The start with the
smaller residual, corrected or plain, is kept. The network changes the start only, never the equation.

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
Light baking is shared and listed separately. Error targets use the worst frame after the first. The iteration count is
picked with knowledge of the reference, equally for all methods.

**Limits known in advance.** PyTorch in eager mode launches many small kernels, and red/black passes compute both colors
and discard one. Ratios between methods hold for this implementation and device only. CPU timings say nothing about a GPU,
and neither says what a WebGPU version would cost. Coarse levels in particular pay launch overhead, not arithmetic.

**Stop rules.** Drop the network if `scaled` or plain `warm` reaches the same worst-frame error in the same time. Drop FLD
for a density range if single scattering is within the path tracing error target there, or if FLD is no closer to the
path-traced image than single scattering.

## Running, once the slot is granted

From this folder, with the environment in `research/README.md`:

```powershell
python -m unittest test_fld
python bench.py tune
python bench.py train
python bench.py solve
python bench.py render
python bench.py fallback
```

Each step writes one JSON file to `results/`.

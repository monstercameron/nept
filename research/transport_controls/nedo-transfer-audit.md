# Does the NeDO story transfer to light?

26 December 2026 · Reading and arithmetic only. Nothing was trained, run or measured for this note.

**Mostly not for rooms, and nobody has shown it for fog.** The NeDO paper does
report learned local scaling, momentum and a global step on cloth. Our room
equation starts with the local scaling already done, has little for momentum
to gain, and spends its difficulty on one mode that a hand-written correction
removes. The room (3 to 9) and fog (1700 to 3600) condition numbers have no
source that we could find. Fog remains worth testing, with classical solvers first.

## Verdict on each claim

| Claim | Status | What the source says |
|---|---|---|
| NeDO learns local scaling, momentum and a global scale | **Supported, on cloth, by its authors** | [Section 5][s5]. Behavior was fitted after training. Other parts of the update differ from the classical method |
| Cloth has condition number 709 | **Supported for one time step** | [Section 5][s5], "Convergence". One hanging sheet, 1,024 vertices. Not a constant of cloth |
| Rooms have 3 to 9 | **Unverified** | Not in the paper, the independent test, or any branch of this repository. Similar in size to our estimate below |
| Rooms have uniform stiffness | **Depends on the form** | True for the equation we iterate. False for the matching energy, where the diagonal is 1/reflectance |
| Fog has 1700 to 3600 | **Unverified** | No source found. The number has no meaning until the operator, grid and boundary are named |
| The independent test fails on scalar static problems | **Supported but too narrow** | [Table 1][probe]. Static cloth, a three-field Poisson problem and a scalar problem **with** inertia also go badly |
| It wins on changing contacts | **Supported with limits** | [Section 3, Table 2][probe]. Wins at soft and medium stiffness, diverges at high stiffness, and loses its case once network cost counts |

## What NeDO shows

Source: Zhou et al., [arXiv 2612.31513v2][paper], and the [released code][code]
at commit `c9134bf`. The analysis in Section 5 is new in v2. We did not find it in v1.

- **Local scaling.** The authors fit step length to gradient / curvature^q.
  They find q near 1 on a garment and 0.7 to 1.1 on the sheet. q = 1 is a
  Jacobi preconditioner.
- **Momentum.** They isolate it with a quadratic energy whose Hessian is
  I + kL, with L the graph Laplacian. Curvature is uniform away from the
  boundary, so local scaling cannot help. For condition numbers from 100 to
  10,000 NeDO ends within a factor of 1.5 of conjugate gradients (CG).
  **"For smaller condition numbers, CG is faster."** Rooms are in that range.
- **Global scale.** The best step divided by the step taken has median 0.97 on
  the sheet. On the garment with contact it is 0.71, so the step overshoots
  by about 40%. "Exact line search" describes the sheet only.
- **Comparison.** After 30 iterations on the sheet, NeDO leaves 9.7e-6 of the
  energy gap, Jacobi-preconditioned CG 8.0e-6, plain CG 7.1e-5. NeDO matched
  the classical method there. Its speed case rests on cost per iteration.
- **Not just those three parts.** The Jacobi direction and previous update
  explain 72% of a NeDO step. The other 28% is something else.

Two mismatches matter for anyone reusing the weights:

- The paper selects three iterations of history. The released
  [network][net] reads one (9 inputs). The stated 113,574 parameters
  also match one. Which model produced Section 5 is **uncertain**.
- The paper describes one scalar scale. The code outputs three, one per axis,
  shared by the mesh. Each log step lies between −3 and +1, so the scale can
  grow by at most e per update. It starts at 0.0001, in meters. Going from there
  to order one takes at least ten updates. Radiance has no meters, so any
  test of released weights must first fix a unit conversion.

## What the independent test shows

Source: Xikai Liu, [A Learned Cloth Optimizer Outside Cloth][probe], draft of
21 December 2026, with [code and logs][probecode] at `9eb739b`. It is
independent of the NeDO authors. It is also a single-author draft on alphaXiv,
written with an AI assistant, using a CPU port, at most 400 vertices, mostly
one seed, and only the 5 December checkpoint. **Our range uses the 8 December
checkpoint, which it did not test.** It contains no light transport.

Conditioning alone does not explain its failures. These are condition numbers
after Jacobi scaling, from the draft and its logs:

| Problem | Condition | Has inertia | NeDO gap after 10 updates | Best classical, 10 |
|---|---:|---|---:|---:|
| Cloth at the training step | 69 | yes | **0.0015** | 0.014 |
| Rope | 17 | yes | 0.00097 | **0.000018** |
| Water height field, one scalar | **20** | yes | 1.0 | **0.00004** |
| Poisson, one scalar | 146 | no | worse than start by 40 | **6e-8** at 40 |
| Poisson, three fields | 146 | no | 0.13 at 40, diverges by 300 | **5e-7** at 40 |

The height field is easier than the cloth by condition number, has inertia,
and NeDO makes no progress. The author suspects scalar unknowns moving on one axis.
Fields per vertex, units and distance from the training data were
not separated. Radiance in one color channel is a scalar unknown. This is the
closest published warning for light.

On contacts, NeDO is 2.5 to 3 times ahead of L-BFGS for disc piles at
k dt²/m = 2.5 and 25, and diverges at 250. Soft particles win with a neighbor
graph (0.00014 against 0.00082). Without edges L-BFGS is slightly ahead
(0.0011 against 0.00082). The draft attributes the wins to contacts
switching within a step. It did not isolate that cause. With network cost
charged, it finds "no case for granular piles".

## Our room math

[solver.py](../solver.py) solves, per color channel, with R the diagonal
reflectance matrix and F the hit probabilities from [rooms.py](../rooms.py):

    (I − R F) x = b          residual r = b + R F x − x

F has nonnegative entries and rows that sum to one. All patches have equal
area, so exact F is symmetric. The sampled F is only approximately symmetric.

**A matching energy exists only for symmetric F.** With 0 < reflectance < 1:

    J(x) = ½ xᵀ(R⁻¹ − F)x − xᵀR⁻¹b        gradient = −R⁻¹ r

**The local scaling is already there.** Flat patches cannot see themselves, so
the diagonal of R⁻¹ − F is 1/reflectance. Dividing the gradient by it gives −r.
A plain bounce therefore **is** the Jacobi step. In the energy form the
diagonal varies by up to 4.5 times per channel, because
[material](../rooms.py) uses factors from 0.22 to 1. "Uniform stiffness" is
true only after this scaling.

**Absorption plays the part of inertia.**

    R⁻¹ − F = (R⁻¹ − I) + (I − F)

The first term is a positive diagonal. The second acts like a graph Laplacian.
With uniform reflectance p this is proportional to I + kL with k = p/(1 − p),
the form of the authors' momentum test. A lossless closed room is the
static case, and it is singular.

**Bound.** After scaling, the symmetric operator is S = I − R^½ F R^½, and
cond(S) ≤ (1 + p_max)/(1 − p_max). Our two material ranges give at most 2.6 to
16 (dark) and 17 to 49 (bright). If light mixed perfectly, F = 11ᵀ/N, then
cond(S) = 1/(1 − mean reflectance), or about 1.6 to 6.6 over the sampled range.
So 3 to 9 is a believable size for our rooms. **It is not a measurement,** and
squared-residual objectives would square it.

**One mode carries most of it.** In the perfectly mixed room every eigenvalue
except one equals 1. The hand-written correction in `solver.py`,
C = R mean(r)/(1 − mean(p)), solves that mode exactly and leaves condition 1.
A condition number with a single outlier is easy for CG too. Matching cloth
and room by condition number alone would not match their difficulty.

### How much could momentum add?

The ratio of worst-case rates between a fixed-step method and an optimal
momentum method depends only on the condition number:

| Condition | Fixed-step factor | Momentum factor | Iterations saved, at most | Heavy-ball coefficient |
|---:|---:|---:|---:|---:|
| 3 | 0.500 | 0.268 | 1.9× | 0.07 |
| 9 | 0.800 | 0.500 | 3.1× | 0.25 |
| 709 | 0.9972 | 0.928 | 27× | 0.86 |
| 1700 | 0.9988 | 0.953 | 41× | 0.91 |
| 3600 | 0.9994 | 0.967 | 60× | 0.94 |

Our existing [ablation](../DEVLOG.md) (entry 004) agrees with the small end.
The fitted constant for the previous step is **0.042**. The fitted schedule
uses 0.03 to 0.09 after the first step. Read as a heavy-ball coefficient,
that suits a condition number near 2 to 3 once the mean correction is applied.
This is an analogy, since the full update has three terms.

Three more facts limit the comparison:

1. NePT outputs three coefficients per channel. It has no per-patch output, so
   it **cannot** learn NeDO's local scaling. Its previous-step coefficient is
   capped at 0.65 and its residual coefficient at 1.65. The optimal
   heavy-ball step at condition 709 needs about 0.86 and 3.7 with the largest
   eigenvalue scaled to 1. **The current model cannot express the fog setting.**
2. Entry 004 found real value in adapting to the input (0.505% against 0.736%
   for the frozen schedule at four steps). The strongest iterative baselines
   there were Anderson(1) and the mean correction. **CG and Chebyshev
   were never tested on these rooms.** A win over the best classical method is open.
3. Within a frame, visibility is fixed and the equation is linear. Nothing
   switches the way a contact does. A moving crate changes F **between**
   solves. The contact result gives no direct reason to expect a win for light.

## Fog: name the operator first

| Form | What sets the condition number |
|---|---|
| Scattering integral, I − wK, w = scattering albedo | At most (1 + w)/(1 − w) in the matching norm. Loss through the boundary lowers it. Largely independent of the grid |
| Diffusion, −div(D grad) + sigma_a | Grows as 1/h². About 1 + 12D/(h² sigma_a) in a uniform periodic 3D medium. Contrast in D makes it larger |
| Either form, squared residual | The square of the above |
| Flux-limited diffusion | Nonlinear. No single number |

1700 to 3600 can come from very different cases. By our arithmetic, a uniform
diffusion grid with zero boundaries and no absorption gives this range at
about 64 to 93 interior cells per side. In the integral form a lossless slab needs
roughly 73 to 107 mean free paths, a dense cloud and not haze. These are
illustrations. **We do not know which, if either, was meant.** The theory
does support the direction: plain scattering iteration slows as the
scattering ratio approaches one in thick media ([Section 1][dsa]).

The fog solver on the `research/opus-wavelet` branch uses the flux-limited
form and explicitly assumes no energy. Its committed README says "UNTESTED". NeDO's
training objective does not apply to it as written.

## Normalization rules

A comparison is meaningless unless these are fixed and reported:

- **Matrix.** Report cond(S) after Jacobi scaling. The draft does this. The
  paper does not say whether 709 is before or after scaling, so 709 and the draft's 69
  must not be compared directly.
- **Spectrum.** Also report the condition after removing the slowest 1 and 8 modes.
- **Symmetry.** Symmetrize F with area weights before using CG or an energy.
  Otherwise use GMRES and compare residuals and solution error.
- **Units.** Divide each channel by the RMS of b. Rescaling a lamp by 1,000
  must not change the relative error curve.
- **Work.** Count applications of F, then report time. A learned step also pays
  for its reductions and inference.
- **Metric.** Score relative energy gap and radiance error. A low residual is not enough.

## Proposed photon control

**Hypothesis under test.** Learned momentum and local scaling help light transport for
the reason they help cloth: many slow modes and uneven curvature.

**Step 0, check the answer with photons.** For each room, emit photons from the
lamp, trace them with fresh rays and absorb each with probability 1 − p. Tally
arrivals per patch. Compare with the converged solve. Two independent halves
give the noise. Absorbed power must equal emitted power within that noise. This
checks the equation without sharing its sampled matrix. Solver errors below
the photon and matrix noise count as ties.

**Step 1, classical only.** Measure the spectrum and the applications of F to reach
1% and 0.1% error. Use plain bounce, mean correction, tuned Chebyshev, CG, CG
after removing the mean mode, and Anderson(3).

| Case | Condition | Slow modes | Diagonal |
|---|---:|---|---|
| A. Original rooms | as measured | one | as generated |
| B. Closed room, high reflectance | 700, 1700, 3600 | one | uniform |
| C. Diffusive medium | 700, 1700, 3600 | many | uniform |
| D. C with uneven density and absorption | matched to C after scaling | many | uneven |

B and C have the same condition number. If that number were the whole story,
they would behave alike. We predict that mean-mode CG solves B quickly and not C.

**Step 2, learned.** Train one small model per architecture on separate seeds
from all four cases. Widen the coefficient ranges first. Compare the full model
with versions lacking the previous step, the per-cell output, or the learned
global scale. Include a frozen schedule and a schedule chosen only from an
estimated condition number. Test on 64 new rooms or media per case. The old test seeds are spent.

**Step 3, the contact analogy.** Repeat C and A with F fixed, with F changed
between warm-started solves, and with F swapped once at iteration four. Restart CG at the swap.

**Decision rules, fixed before running.** A learned method wins a case if its
error is at most 0.8 times the best classical error at 4 **and** 8 applications
(geometric mean over scenes), with a 95% bootstrap interval below 1. A practical win also needs less time to 1% error.

| Prediction | Refuted if |
|---|---|
| P1. No learned win in A or B against mean-mode CG | A learned method wins either |
| P2. Removing the previous step costs under 1.3× error in A and over 3× in C | Either bound fails |
| P3. Per-cell scaling adds under 10% in C and helps in D | It wins in C, or adds under 10% in D |
| P4. Learned momentum matches CG within 1.5× in C without beating it | It wins in C, or trails by more |
| P5. Any learned gain over restarted CG appears only with the mid-solve swap | It wins with F fixed |

**Stop rule.** If mean-mode CG or Chebyshev reaches the photon noise in four
applications for case A, stop learning room solvers. If P4 holds and the learned
step is slower than CG, stop for fog as well. A P1 or P4 failure in the learned
method's favor would make this audit's main conclusion wrong.

The released NeDO weights are an optional extra arm, on symmetric cases only,
with RGB in the three axes and the first Jacobi step scaled to 0.0001 RMS.
Their failure would say little about a model trained on light.

## Safe wording until then

> NeDO's authors found that their cloth optimizer learned behavior similar to
> local scaling, momentum and a line search. Our diffuse room equation already
> includes the local scaling, and our fitted updates use little momentum. Whether
> learned updates help in dense scattering media is untested.

## Sources and gaps

**Read in full or in the cited sections:** [NeDO v2][paper] Sections 3 and 5
and the ablations, the released [network][net], the [independent draft][probe]
with its stored logs, and entries 001 and 004 of our [log](../DEVLOG.md).
The introduction of [Uniform convergence of DSA][dsa] was used for the scattering ratio.

**Uncertain:**

- The origin of 3 to 9 and 1700 to 3600. A search of the web and every
  branch here found nothing. That does not prove no source exists.
- The time step behind 709, and whether it includes scaling.
- Two relevant radiosity sources did not download: Baranoski, Bramley
  and Shirley on [iterative radiosity solvers](https://legacy.cs.indiana.edu/ftp/techreports/TR429.pdf),
  and Arvo, Torrance and Smits on [error in global illumination](https://history.siggraph.org/?p=119681).
  Nothing above relies on them. Read the first before running Step 1.
- The bounds, the mixed-room estimate, the momentum table and the fog examples
  are our derivations. They have not been checked numerically on a scene.

[paper]: https://arxiv.org/abs/2612.31513v2
[s5]: https://arxiv.org/html/2612.31513v2#S5
[code]: https://github.com/zhojyu/nedo/tree/c9134bfb432291fb196ecbac6e19c8f402718c62
[net]: https://github.com/zhojyu/nedo/blob/c9134bfb432291fb196ecbac6e19c8f402718c62/nedo/nn/network.py
[probe]: https://www.alphaxiv.org/abs/2612.nedo-outside-cloth.pdf
[probecode]: https://github.com/iamGeoWat/nedo-beyond-cloth/tree/9eb739b844471890d80b8021586975fda2b0cc28
[dsa]: https://arxiv.org/pdf/2609.31346

# Fast robust (L1) gradient reconstruction

**Status: design and code only. Nothing here has been compiled, tested or timed.** Every number below comes from a cited paper, a cited source file or the parent study. Estimates are marked as such.

## Question

Wang et al. 2026 [1] show L1 and L2 Poisson reconstructions at 1920x1080 on an RTX 5090. L1 takes 300 ms and L2 takes 11 ms. Their equal-time comparison charges the L2 time, including where L1 images are shown. Two separate questions follow:

1. **Solver.** How fast can the L1 minimum be reached?
2. **Use.** At equal total time, does a robust loss beat the variance-weighted L2 of the [parent study](../README.md)?

A yes to the first does not imply a yes to the second.

## What is already known

- **The 300 ms is probably a solver schedule, not a property of L1.** The public solver from the gradient-domain authors [2] runs 20 reweightings of 50 conjugate gradient steps for L1 and one round of 50 for L2. That is 20 times the work, close to the 27 times in [1]. This link is an inference: [1] does not name its solver, iteration counts or alpha.
- **The published objective** is `sum 0.2|x-P| + |dx x-Gx| + |dy x-Gy|`, with RGB vector lengths and L1 on the pixel term as well [2].
- **L1 is not always better.** In [1], L1 has the higher LPIPS error in every scene of Figure 8 for their own method. Its MSE is lower in two scenes and higher in Classroom. Figure 12 reports dark L1 images when the primal image is noisy. Kettunen et al. [3] prefer L1 because it suppresses outliers.
- **Robust alternatives exist.** Huber reconstruction [4] and removal of gradient outliers by least trimmed squares [5] have both been published for this problem. Control variates with variance-based weights [6] are close to our weighted L2.
- **The solver parts exist too.** Reweighted least squares for total variation (lagged diffusivity) [7], multigrid for its linear systems [8, 9], split Bregman [10] and diagonally scaled primal-dual steps [11] are all standard.
- **Learned reconstruction** exists for this problem [12, 13].

No novelty is claimed for any part. We found no paper that times a multigrid robust solver for gradient-domain rendering, but the search was short, and [4] to [6] were seen only as abstracts, slides summaries or code pages.

## Design

One loss covers everything: the pseudo-Huber function with threshold `d`, applied to `s = sqrt(weight) |residual|`. Small `d` gives L1 and large `d` gives the parent study's L2. With variance weights, `d` is measured in standard deviations.

| Solver | Per outer step | Role |
|---|---|---|
| Published schedule | 50 conjugate gradient steps | Baseline. Ours adds diagonal scaling, so it is not weaker |
| Reweighting + multigrid | New weights, new hierarchy, one V(2,2) step | Main candidate |
| Splitting (ADMM) + multigrid | Shrink residuals, one V(2,2) step, same hierarchy | Avoids rebuilding |
| Primal-dual | Two local passes, no hierarchy | Cheapest step, many needed |

Each partial reweighting step cannot raise the energy, so stopping early is safe. A dual lower bound (`robust.lower_bound`) limits how far any image is from the true minimum without trusting another solver.

The published schedule here uses the same `d` sequence as [2], scaled by image brightness, with `sqrt(r^2 + d^2)` in place of `|r| + d`. It is a reimplementation, not their code.

## The bar

From the parent study's 512x512 measurements, four samples per pixel cost 6.0 ms, so one more sample costs about 1.5 ms. One V(2,2) step costs about 1.1 ms and setup about 0.5 ms.

- *Estimate:* two L2 steps plus four reweightings take about 9 ms. The published schedule takes about 370 ms on the same GPU.
- Weighted L2 was done in 2.6 to 6.9 ms. A 9 ms robust solve therefore gives L2 roughly 2 to 6 ms for one to four more samples. Two more samples lower noise by about 18%.

So a large speedup over the published schedule looks likely, but beating weighted L2 at equal time is a hard target.

**Reasons it may fail.** Variance weights already mute noisy edges, including those with visible outliers. L1 follows medians, so it loses light when noise is skewed. A thin bright line and an outlier look alike to any per-edge loss.

## Measurements

Solver residual and image quality are reported separately, always.

- **Solver:** remaining L1 energy above the minimum, with the dual bound for the minimum itself.
- **Image:** relative RMS error against a 16,384-sample reference, brightness change, 99.9th percentile error (spikes), and error and contrast on thin bright detail.
- **Time:** sampling plus solve. `race.py` compares each robust result with the best weighted L2 result of the same or lower total time, where L2 may spend it on steps or on samples.

| Data | Cases | Reported as |
|---|---|---|
| Synthetic | `syn_clean`, `syn_outliers`, `syn_fireflies` | Mechanism checks only, never as rendering results |
| Rendered | doorway, slats, spheres, room1001, and `nook` (new, rare bright paths) | Main result, 512x512 |
| Rendered with history | Same scenes, camera and lamp moved between frames | Quality only, not timed |
| 1920x1080 | Doorway | Separate table. The parent study found this size inconclusive because of clock drift |

**History.** Geometry tests find hidden pixels but not changed light. Robust loss rejects stale history only if history does not far outweigh the new samples, so the run is repeated with `--cap 1`.

## Is a learned step justified?

**Not now.** In the parent study the network matched four constants and was never fastest. One network step cost as much as a V(2,2) step.

`quality.py` measures the remaining room directly. It takes robust weights from the *reference image* and solves once. This is a diagnostic, not a method. A small network that predicts weights is worth trying only if both hold on rendered scenes:

1. These ideal weights cut error by at least 15% compared with the best hand-set `d`.
2. The robust method already matches weighted L2 at equal time, leaving room for the network's cost.

## Decision rules, fixed before any run

- Choose `d`, `kappa` and `omega` on synthetic cases and training rooms only (`room1` to `room999`).
- **Solver success:** within 1% of the minimum on the energy scale at least 5 times faster than the published schedule, on all five scenes.
- **Practical success:** lower image error than equal-time weighted L2 on at least three of five scenes, by more than the spread across seeds, with brightness change under 1%.
- Failing the second is reported as a negative result, even if the first holds.

## Limits known in advance

- Variance weights are computed on the CPU and not timed. All variance-weighted methods share that cost, but the fixed-weight ones do not pay it.
- Diffuse scenes only, no ReSTIR. Reused samples are correlated, which the weights ignore.
- Different GPU from [1]. Times cannot be compared with 300 ms or 11 ms directly.
- `race.py` uses one noise seed per run. Repeat it with `--seed`.

## Run order

Needs the parent study's setup. Run in this folder. Runs are sized to take about a minute each, which is unverified. The tests and `quality.py` cases are independent, but `race.py` must have the machine to itself.

```
python -m unittest test_l1.CPU
python -m unittest test_l1.GPU
python quality.py syn_clean        # also syn_outliers, syn_fireflies
python quality.py room1            # also room2, room3: choose d here
python race.py room1               # choose kappa and omega here
python quality.py doorway          # also slats, spheres, room1001, nook
python quality.py doorway --history
python quality.py doorway --history --cap 1
python race.py doorway --delta D   # also slats, spheres, room1001, nook
python race.py doorway --delta D --size 1920x1080 --extra 2
```

## Sources

[1] Wang et al., *Gradient-Domain ReSTIR Path Tracing*, 2026. Text read, sections 1, 2 and 5. https://projects.shuangz.com/ReSTIR-GDPT-eg26/ReSTIR-GDPT-eg26.pdf
[2] Public screened Poisson solver (NVIDIA 2015, modified by Manzi and Kettunen). Presets and weight code read. https://github.com/mmanzi/gradientdomain-mitsuba/tree/master/src/integrators/poisson_solver
[3] Kettunen et al., *Gradient-Domain Path Tracing*, 2015. Relevant passages read. https://mediatech.aalto.fi/publications/graphics/GPT/kettunen2015siggraph_paper.pdf
[4] *Huber loss reconstruction in gradient-domain path tracing*, Aalto thesis. Search summary only. https://aaltodoc.aalto.fi/items/dbbe46e1-2da1-49ae-a07a-50d9ec9643a7
[5] Ha et al., *Gradient Outlier Removal for Gradient-Domain Path Tracing*, 2019. Abstract summary and code page. https://github.com/CGLab-GIST/robust-fit
[6] Rousselle, Jarosz and Novák, *Image-Space Control Variates for Rendering*, 2016. Search summary only. https://cs.dartmouth.edu/wjarosz/publications/rousselle16image.html
[7] Vogel and Oman, *Iterative Methods for Total Variation Denoising*, 1996. Search summary only.
[8] Han and Lee, *Multigrid Method for Total Variation Image Denoising*, 2002. Search summary only. https://koreascience.kr/article/JAKO200225051942412.page
[9] Bolten, MacLachlan and Kilmer, *Multigrid Preconditioning for Regularized Least-Squares Problems*, 2023. Abstract read. https://arxiv.org/abs/2306.11067
[10] Goldstein and Osher, *The Split Bregman Method for L1 Regularized Problems*. Search summary only. https://ww3.math.ucla.edu/camreport/cam08-29.pdf
[11] Pock and Chambolle, *Diagonal Preconditioning for First Order Primal-Dual Algorithms*, 2011. Abstract summary only. https://doi.org/10.1109/ICCV.2011.6126441
[12] Kettunen, Härkönen and Lehtinen, *Deep Convolutional Reconstruction for Gradient-Domain Rendering*, 2019. Search summary only. https://doi.org/10.1145/3306346.3323038
[13] Guo et al., *GradNet*, 2019. Search summary only. https://github.com/guojienju/GradNet

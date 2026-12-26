# A learned optimizer for gradient-domain rendering

**The network saves no time.** It was not the fastest method in any of eight held-out tests. The multigrid network needs no more steps than a V(1,1) multigrid cycle, and usually fewer, but V(2,2) needed the fewest steps every time. A few trained constants do nearly the same job as the network. Weighted gradient-domain reconstruction itself works well: 3.4% image error on the doorway, versus 15.1% for plain path tracing with the same number of paths.

## Results

Time to bring image error within 10% of the converged reconstruction, at 512x512, in milliseconds. "Hand-written" is the fastest of Jacobi-PCG and four tuned multigrid-PCG cycles.

| Scene | Samples | Hand-written | Learned constants | Network |
|---|---:|---:|---:|---:|
| Doorway | 4 | 6.3 (Jacobi) | **4.9** | 5.3 |
| Slats | 4 | **2.6** (V(2,2)) | 3.9 | 3.4 |
| Spheres | 4 | **3.7** (V(2,2)) | 5.3 | 4.5 |
| Room 1001 | 4 | 6.9 (V(2,2)) | **6.5** | 6.9 |
| Doorway | 16 | **5.8** (V(0,1)) | 5.9 | 6.4 |
| Slats | 16 | **1.6** (V(2,2)) | 2.3 | 2.3 |
| Spheres | 16 | **2.6** (V(2,2)) | 5.3 | 3.4 |
| Room 1001 | 16 | **5.8** (V(2,2)) | 8.6 | 7.7 |

Differences below roughly 20% are within measurement noise. Every method, step count and miss is in [summary.txt](results/summary.txt). On slats every method reached the target.

Image error in percent, relative RMS in linear RGB. The reference uses 16,384 samples and its own noise is 0.4-0.6%.

| Scene | Samples | Noisy input | Plain, same paths | Fixed weights | Variance weights |
|---|---:|---:|---:|---:|---:|
| Doorway | 4 | 33.7 | 15.1 | 4.0 | 3.4 |
| Slats | 4 | 32.6 | 14.5 | 6.8 | 6.0 |
| Spheres | 4 | 25.9 | 11.6 | 2.9 | 2.3 |
| Room 1001 | 4 | 40.9 | 18.2 | 3.1 | 2.2 |
| Doorway | 16 | 16.8 | 7.6 | 2.0 | 1.6 |

**Sampling cost.** At 512x512, four gradient samples (20 paths per pixel) took 6.0 ms and plain tracing with 20 paths took 5.6 ms. Reconstruction costs about as much as sampling here.

**Does the network matter?** Barely. On validation rooms, the energy gap after one step was 10^-2.37 with the network and 10^-2.35 with four constants. After three steps it was 10^-4.54 versus 10^-4.32. Training levelled off within a few hundred updates.

**Energy falls while the image gets worse.** On the doorway at 4 samples, stopping at step 22 gave 2.96% error, but the fully converged solution has 3.44%. Room 1001 shows the same (2.06% versus 2.21%). The minimum of this noisy energy is not the best image. The energy gap also flatters early steps: after one V(1,1) step about 1% of the gap remained while image error was still 1.9 to 4.5 times the converged value. This is why the tables use image error.

## Limits

- **Clock drift.** The GPU is power capped and the same solve varied from 2.3 to 8.4 ms. Per-step costs were therefore measured as ratios to a fixed solve run just before and after, then scaled by its median (5.8 ms). At the best clock seen, all times are about 2.5 times shorter.
- **1920x1080 is inconclusive.** The fixed 16-step solve ranged from 34 to 120 ms, and two networks using the same kernels differed by 48%. No ranking is claimed. Even the best case is far above the roughly 3 ms that [5] hopes for.
- **Constants are overcharged.** They run through the network kernel with its output switched off, so a dedicated kernel would be faster.
- **Scope.** Four held-out scenes, one noise seed per sample count, diffuse surfaces, still images, L2 reconstruction. One network size was tried, trained for about one to two minutes per variant. Multigrid was tuned on training rooms by energy, not image error.
- `net_v1_dist` is trained on distance to the converged solution of the same noisy problem. It is solver-supervised, not energy-only. It never sees a reference image.

## The problem

For each pixel the primary hit is fixed and *lighting* is reconstructed: outgoing radiance divided by the albedo at that hit. One gradient sample traces a base path and then replays its random numbers in the four neighbouring pixels. That is five full path evaluations. Every edge receives two independent difference estimates, one from each side.

The reconstruction minimizes

```
E(x) = 1/2 sum a |x - P|^2 + 1/2 sum wx |dx x - Gx|^2 + 1/2 sum wy |dy x - Gy|^2
```

`P` is the mean of the base samples and `Gx`, `Gy` are the mean replayed differences. `a`, `wx` and `wy` are inverse variances estimated from the same few samples, smoothed over a small window. `data.problem` takes only the sample sums, so the weights cannot see a reference. The weights treat all estimates as independent. Replayed differences share base paths, so this is an approximation.

## The solvers

All solvers share one outer loop. It takes a proposed move, then finds the exact energy minimum over that move and the previous one. The energy therefore cannot rise, even with random network weights. Only the proposal differs:

- **Jacobi-PCG**: the gradient divided by the diagonal.
- **Multigrid-PCG V(m,n)**: `m` red-black sweeps before and `n` after each coarse correction. The coarse edge scale was tuned per cycle on training rooms.
- **Learned constants**: a multigrid cycle whose final smoothing mixes the coarse correction, two Jacobi hops and the previous move with four trained numbers.
- **Network**: the same cycle, but a 604-value per-pixel network picks the four numbers. It sees weight ratios, the scaled gradient, its neighbour average, the coarse correction, the last gradient and the last move. All pixels, colour channels and scales share it.

The design follows NeDO [1] in reading gradients and short history and in training on the energy after each step. It differs in choosing mixing coefficients rather than emitting the move directly, and in adding coarse levels and an exact line search.

## Prior work

- Gradient-domain path tracing with screened Poisson reconstruction: Kettunen et al. 2015 [2].
- Learned reconstruction: Kettunen et al. 2019 [3]. GradNet [4] already trained with an unsupervised screened Poisson loss, so energy-only training is not new here.
- Gradient-Domain ReSTIR Path Tracing [5] reconstructs with L1 and L2 Poisson solves. It calls the existing neural and filtering reconstructions too slow for real time and names about 3 ms as the hope.

[1] Zhou et al., *Neural Deformable Optimizer*, 2026. https://arxiv.org/abs/2612.31513
[2] Kettunen et al., *Gradient-Domain Path Tracing*, ACM TOG 34(4), 2015. https://mediatech.aalto.fi/publications/graphics/GPT
[3] Kettunen, Härkönen and Lehtinen, *Deep Convolutional Reconstruction for Gradient-Domain Rendering*, ACM TOG 38(4), 2019. https://doi.org/10.1145/3306346.3323038
[4] Guo et al., *GradNet*, ACM TOG 38(6), 2019. https://github.com/guojienju/GradNet
[5] Wang et al., *Gradient-Domain ReSTIR Path Tracing*, Computer Graphics Forum, 2026. https://research.nvidia.com/labs/rtr/publication/wang2026gradient/

Only the abstracts or listings of [2], [3] and [4] were available. [1] and [5] were read in full text form, in part.

## Reproduce

Needs PyTorch with CUDA, NumPy and LLVM's `clang++` (tested with 23.1.5 on Windows ARM64). The CPU library builds on first import. Set `GRADIENT_THREADS` to choose CPU threads. Run in this folder:

```
python -m unittest test_gradient
python tune.py
python train.py --name net_v1 --pre 1 --scale .6 --batch 24 --updates 600 --lr 4e-3 --minutes 2.2
python train.py --name const_v1 --constant --pre 1 --scale .6 --batch 24 --updates 150 --lr 5e-3
python train.py --name net_v1_dist --loss distance --pre 1 --scale .6 --batch 24 --updates 400 --lr 4e-3 --minutes 1.1
python train.py --name net_local --min-size 2000000000 --steps 10 --batch 24 --updates 500 --lr 4e-3 --minutes .9
python train.py --name const_local --constant --min-size 2000000000 --steps 10 --batch 24 --updates 80 --lr 5e-3 --minutes .4
python bench.py --size 512 --reference 16384 --gpu-reference --scenes doorway slats spheres room1001 --out quality_512
python bench.py --size 512 --reference 16384 --gpu-reference --scenes doorway slats spheres room1001 --seed 131 --spp 16 --out quality_512_16spp
python gpu_cost.py --sizes 512x512 --repeats 8
python gpu_cost.py --sizes 1920x1080 --repeats 6 --block 40
python report.py
```

`net_v1` was trained with 24 coarse sweeps per cycle and the later runs with 12, now the default. Training runs stop at a time limit, so weights will differ slightly. `gpu_bench.py` checks the GPU build against the CPU and gives raw times. `gpu_512.json` and `gpu_doorway.json` are its output. They are affected by clock drift and are not used in the tables.

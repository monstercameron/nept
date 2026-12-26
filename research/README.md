# NePT research

**[Final report and evidence index](THESIS.md)** · [Read on GitHub Pages](https://monstercameron.github.io/nept/thesis/)

NePT is a Python and CUDA experiment in learning iterative corrections to diffuse light transport. Small networks update patch lighting, distribute camera samples and fill in skipped measurements. This folder holds the experiments that preceded the [WebGPU renderer](../demo/README.md).

Read the [research log](DEVLOG.md) for the motivation, equations, controls, measurements and caveats of all eighteen experiments.

## Completed light transport studies

- [Screen-space ray clusters](RAY_CLUSTERS.md) test whether one decision per tile can replace individual shadow and reflection samples.
- [Neural vs inference-free rendering](RANGE_FPS.md) compares the current 1080p tour in both orders and checks 503 image pairs.
- [Moving shadow history](SHADOW_HISTORY.md) checks whether a sliding object changes a stationary receiver's view of the light.
- [Ray traversal](TRAVERSAL.md) tests whether ordering the same lighting queries and ending ceiling visibility rays early can increase frame rate at 1080p.
- [Taught bounce for moving props](MOVER_BOUNCE.md) stopped before training. A room-only lighting field missed the 15% median error target in both poses.
- [Sliding samples](SLIDING.md) found that inserting samples near shadow edges beat sliding a grid in all 28 development scenes at 2,304 queries per frame.
- [Photon relaxation](PHOTONS.md) found that spreading photons with the frozen cloth network degraded all four fresh images.
- [Smoke lighting](SCATTERING.md) compares diffusion solvers and tests the world-space lighting used for muzzle smoke.
- [Shoothouse measurements](TRANSPORT.md) covers renderer changes with image comparisons, timings and ablations.

## Selected results

All of these come from the log. Timings were taken on one RTX Spark N1X and exclude window drawing.

| Experiment | Finding |
|---|---|
| 001 | Four learned steps reached 0.440% error versus 1.320% for the hand-written uniform correction. They took longer, and eight uniform steps were both faster and more accurate. |
| 004 | A fixed schedule averaged from the network gave nearly the same displayed image as the live network in two simple rooms. Mean patch error over 64 rooms was 0.736% versus 0.505%. |
| 014 | The trained networks worked unchanged in a new scene. Removing all three gave essentially the same image error and similar speed. |
| 016 | Predicting 90% of diffuse patches ran at 108.33 FPS versus 73.17 for the full update at 1080p, with higher lighting error. A fixed blend was equally fast. The trained network lowered mean lighting error by 15.7% against it. |
| 017 | Sampling half of the rough-metal pixels, with fewer rays per sampled pixel, ran at 213.73 FPS versus 119.95 for the previous camera. Most of the gain came from tracing fewer rays. The trained blend lowered image error by 4.7% against a fixed filter. |
| 018 | A network that moves each patch separately was about break-even against exact step lengths alone. A coarse solve in the same loop had lower error with one ray gather than the baseline with four, at 3.6 times its frame rate in a small divided room. |

Compare speeds only within a run. Entry 017B records the same mode at 249 FPS in one run and 127 FPS in another, and the cause was not isolated. Most quality tests reuse one scene and motion path.

### Images to compare

| Topic | Images |
|---|---|
| Learned solver vs. path tracing | [NePT](runs/2026-12-25-007/cornell/quality/nept_6.png) · [Path tracer](runs/2026-12-25-007/cornell/quality/classic.png) |
| Networks removed | [With networks](orbital_results/bay_144.png) · [Without](orbital_results/plain_144.png) · [Reference](orbital_results/bay_reference_144.png) |
| Predicted diffuse lighting | [75%](predict_results/neural4_144.png) · [90%](predict90_results/neural10_144.png) · [32× difference](predict90_results/delta_144.png) |
| Predicted reflections | [Previous camera](predict90_results/neural10_144.png) · [Half](ray_results/local/half_local_144.png) · [Quarter](ray_results/local/guard_local_144.png) · [Reference](orbital_results/bay_reference_144.png) |

The interactive pages need a local checkout because GitHub shows HTML as source. Start with [Cornell box](runs/2026-12-25-007/cornell/index.html), [divided room](runs/2026-12-25-005/complexity/index.html) or [moving spheres](runs/2026-12-25-009/selective_results/index.html).

## Environment

| Tested with | |
|---|---|
| OS and GPU | Windows 11 ARM64, NVIDIA RTX Spark N1X, driver 621.47 |
| Python | 3.13.17 |
| Packages | PyTorch 2.15.0+cu135, NumPy 2.5.5, Pillow 13.0.0 |

Other combinations are untested. Install a CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) for your platform, then the remaining packages. Run everything from this folder.

```powershell
cd research
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
# Install PyTorch here using the command from its website.
& $py -m pip install -r requirements.txt
& $py -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- **CUDA is needed for everything after experiment 001.** The kernels are compiled at run time through `torch.cuda._compile_kernel`. This is a private PyTorch function and may change between versions.
- **CPU only:** `experiment.py --device cpu` and the tests that do not use CUDA. CPU and CUDA random streams differ, so numbers will not match the log.
- **Memory:** The largest hit list in experiment 003 takes 2.24 GB. Later benchmarks keep several 1080p renderers in GPU memory at once. The test GPU reports 96 GB. Requirements on smaller cards were not measured.
- **The viewer** was tested on Windows only. FFmpeg is needed on the path for `moving_objects.py`, which encodes video.

## Quick checks

These use the included weights and do not train anything.

```powershell
& $py -m unittest -v
& $py verify_runs.py
& $py experiment.py --load runs/2026-12-25-001/results --out replay
```

The suite has 29 tests and skips the CUDA ones when no GPU is available. `verify_runs.py` matches the files against the SHA-256 manifests of the archived runs. The last command repeats experiment 001 with its frozen weights.

## Viewers

The launchers expect the environment in `research\.venv`.

| Launcher | Command | Shows |
|---|---|---|
| [Launch Rays.cmd](Launch%20Rays.cmd) | `ray_live.py` | Predicted reflections, experiment 017 |
| [Launch Predict.cmd](Launch%20Predict.cmd) | `predict_live.py` | Predicted diffuse lighting, 015 and 016 |
| [Launch Orbital.cmd](Launch%20Orbital.cmd) | `live.py --orbital` | Transfer to the orbital bay, 014 |
| [Launch NePT.cmd](Launch%20NePT.cmd) | `live.py` | Cornell box, 010 to 013 |

Press **A** to cycle modes, **Space** to pause and **M** to switch between selective updates and full rebuilds where available. Allow at least ten frames after switching for the caches to catch up. If a launcher shows nothing, run its command with `python.exe` to see the error.

The FPS counter counts frames drawn into the window, not monitor refreshes.

## Reproduce the experiments

Close other GPU programs before timing. Benchmarks write into the tracked `*_results` folders, so commit or copy the recorded files first and use `git diff` to compare.

| Experiment | Commands in order |
|---|---|
| 001 | `experiment.py`, `benchmark.py`, `experiment.py --load results --seed 70707 --out validation --steps 32 --repeats 8` |
| 002, 003 | `compare.py`, `resolution.py` |
| 004 | `controls.py`, `ablation.py`, `paired.py` |
| 005 | `complexity.py`, `complex_time.py` |
| 006 | `temporal.py`, `temporal_graph.py`, the full-grid replay in the log, `temporal_check.py` |
| 007 | `cornell.py --quick`, `cornell.py`, `cornell_motion.py --spp 32`, `cornell_motion.py --spp 128` |
| 008 | `moving_objects.py --spp 128`, `moving_objects.py --spp 32`, `motion_cost.py` |
| 009 | `selective_bench.py`, `selective_bench.py --label preview --spp 32 --timing-only`, `moving_objects.py --selective --spp 128` |
| 010 | `motion_model.py`, `model_bench.py`, `adaptive_bench.py` |
| 011 | `reconstruct.py`, `reconstruction_bench.py` |
| 012 | `shape_train.py`, `shape_screen.py`, `shape_bench.py`, `shape_profile.py` (arguments in the log) |
| 013 | `hd_bench.py`, `hd_compare.py`, `hd_live.py` |
| 014 | `orbital_bench.py`, `panel_check.py`, `hd_live.py --orbital` |
| 015 | `predict_data.py`, `predict_train.py`, `predict_bench.py`, `predict_live.py --measure` |
| 016 | `predict_data.py`, `predict_train.py --ten`, `predict_bench.py --ten`, `predict_cycle.py` |
| 017 | `ray_train.py`, `ray_bench.py`, `ray_train.py --local`, `ray_bench.py --local`, `ray_reference_fps.py`, `ray_reference_fps.py --continuous` |

- **Training for 015 to 017** needs `predict_results/cornell.pt`, a 166 MB teacher that is not included. `predict_data.py` rebuilds it. `ray_train.py --local` and the viewers do not need it.
- **`temporal_check.py`** needs the output of `complexity.py`. **`ray_reference_fps.py`** needs all three reference images from `ray_bench.py --local`, and `panel_check.py` those from `orbital_bench.py`. Only frame 144 is included.
- **Retraining** may give slightly different weights. Keep the included checkpoints if you want to match the log.
- **To freeze a new run of experiment 001**, use `archive.py <new-name> results validation`. Existing archives cannot be overwritten.

## Contents

| Path | Contents |
|---|---|
| `*.py`, `*.cu` | Current solvers, scenes, benchmarks and CUDA kernels |
| `test_*.py` | Tests |
| `*_results/` | Measurements, checkpoints and selected images for 010 to 017 |
| [runs/](runs/README.md) | Archived runs, manifests and older source versions |
| [comparison/](comparison/index.html) | Experiment 002 |

The parent project's `tools/export.py` turns three of these checkpoints into the browser's network file:

| Network | Checkpoint |
|---|---|
| Diffuse lighting | [predict90_results/predict.pt](predict90_results/predict.pt) |
| Reflections, orbital bay | [ray_results/local/weights.pt](ray_results/local/weights.pt) |
| Reflections, Cornell | [ray_results/weights.pt](ray_results/weights.pt) |

The code, weights and rendered images here are original work and use only procedural scenes. They fall under the project's MIT license.

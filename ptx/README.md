# Range 20 without a browser

The Range 20 shoothouse with its whole GPU pipeline in NVIDIA PTX and OptiX, driven by a Windows ARM64 program written as raw machine code. It draws the same 1080p picture as the [WebGPU renderer](../demo/) and was built and measured on one machine: an RTX Spark N1X laptop (ARM64 Windows, 6,144 CUDA cores).

## What it is, and what it is not

- **The GPU code is PTX, but most of it was not typed by hand.** [compiler/](compiler/) is a small WGSL-to-PTX translator written for this experiment. It reads the exact shader text of the WebGPU demo, plus the reworked passes in [shaders/](shaders/), and emits PTX. NVIDIA's `ptxas` and driver turn that into GPU machine code.
- **The host is ARM64 machine code.** [host/range.hex](host/range.hex) holds every instruction word with its mnemonic beside it, in the style of neon-3d's zerolang sources. No compiler, assembler, linker or C runtime takes part: Python encodes the words, and `kernel32` is the only static import. `nvcuda`, OptiX and the window functions are loaded at run time.
- **The game itself is not ported.** The host replays the recorded state of the seed-23 tour: object poses, particles and light switches. The JavaScript game rules and the physics engine still produce that recording. Cloth, light transport, visibility, shading and every image pass run live, and so does the free camera.
- **It needs an RTX GPU with the same shader model** (`sm_121`) and an ARM64 Windows machine.

## Build and run

The build needs CUDA's `ptxas`, Python with NumPy and Pillow, and Node.js. The first two steps are needed once.

```sh
# from demo/: record the tour and the reference images (about 5 GB)
CAP_STATES=0,5,6,221,222,279,280,713,714,1500,1501,3071,3072 node ../ptx/tools/capture_state.mjs

# from ptx/
python tools/bake_textures.py     # mip chains
python compiler/build.py          # WGSL to PTX to GPU code
python host/bake.py               # range.pak: scene, kernels, tour, prebuilt driver calls
python host/range.py              # range.hex and build/host/range.exe
```

`python host/build.py` rebuilds the program from `range.hex` alone.

| Command | Result |
| --- | --- |
| `range.exe` | Plays the tour in a window |
| `range.exe fast` | The same without waiting for the display |
| `range.exe bench <warmup> <frames>` | Offscreen timing, written to `range.times` |
| `range.exe dump <frames>` | Saves the captured frames, written to `range.frames` |

In the window, hold the left button to look, use WASD and QE to fly and Shift to fly faster. Space stops time, T returns to the tour and Escape quits. The first start after a driver change compiles the ray programs and can take over a minute. Later starts take about half a second.

## Check it

| Command | Checks |
| --- | --- |
| `python host/check_a64.py <llvm-objdump>` | Every machine word against an independent disassembler |
| `python tools/verify.py 6` | The plain translation, pass by pass, against WebGPU's own buffers |
| `python tools/fused.py` | The optimized frame against WebGPU, from identical starting states |
| `python host/compare.py` | A continuous host run against WebGPU's images |
| `python host/versus.py 3` | Speed against WebGPU, alternating runs |
| `python host/race.py 60 1800 6 host other` | Two builds of the host against each other |

## Results

Both programs played the same recorded 3,540 frames of the tour at 1920×1080 after 60 warm-up frames. The five rounds alternated between them on December 27, 2026. The laptop was shared with a language model server and other work, so compare the ratios, not the absolute rates.

| Renderer | Median FPS | Range | Host CPU per frame |
| --- | ---: | ---: | ---: |
| PTX and ARM64, two frames in flight | 197.2 | 176.5–202.8 | 0.87 ms |
| WebGPU, unlimited queue | 105.2 | 104.2–106.0 | GPU-bound |
| WebGPU, two frames in flight | 73.4 | 73.2–76.5 | 1.49 ms |

PTX ran **1.88 times** as fast as WebGPU at its best (1.68–1.92 per round) and 2.67 times as fast with the same queue depth (2.41–2.76). An unlimited queue suits a benchmark but not a game, because every queued frame adds delay. WebGPU ran natively through Dawn in Node.js, not in a browser, and part of its loss at a short queue comes from how Node.js learns that a frame has finished. Neither side simulates the game or presents to a display.

The language is not the main reason. Rays on the RT cores, which WebGPU cannot reach, made the largest single difference: gathering light took about 0.11 ms instead of 1.85 ms, and reflections 0.11 ms instead of 1.13 ms.

Each round is in [results/versus.json](results/versus.json).

Image agreement with WebGPU:

| Test | PSNR |
| --- | ---: |
| One frame from WebGPU's state, six frames | 51.3–56.2 dB |
| Continuous run from frame 0, thirteen frames | 43.1–56.1 dB |

The low end of the continuous run is frames 1500 and 1501. The swinging banner amplifies tiny rounding differences over 1,500 steps and hangs slightly differently there.

## How a frame works

1. The host writes one packet of changed state into memory shared with the GPU and fires a prebuilt list of driver calls. Nothing is allocated, looked up or validated per frame.
2. Cloth: two passes of the NeDO network over 2,688 vertices.
3. Light transport over the vertices, with rays through OptiX.
4. Visibility: one ray per 2×2 pixels, then more only where the four neighbours disagree about the triangle.
5. `surface` and `light` shade both samples of a pixel. Only one of them is ever stored.
6. `resolveTile` tone maps, runs the learned temporal filter and writes the finished pixel. `shutter` then touches only the blocks that move.

## What made it faster

- Rays go through the RT cores instead of a tree walk in a shader.
- Passes that only handed images to each other were merged. Most of the G-buffer now lives in registers, and what remains is packed into 4- and 8-byte words.
- Neighbouring pixels share unpacked data through group memory or warp shuffles.
- The cloth network multiplies packed 16-bit weights directly, 16 vertices per warp, instead of converting each weight to a float for 4 vertices on 96 threads. Its main pass takes 0.4 times as long.
- The motion blur proves from motion bounds that most of its samples need no test.

Ideas that were measured and did not help: letting the GPU read the CPU's packet in place, smaller groups for the temporal filter, tighter register limits and folding clamps into the preceding instruction.

## Files

| Path | Contents |
| --- | --- |
| `compiler/` | WGSL parser, PTX code generator, the cloth network generator and the build |
| `shaders/` | Passes rewritten for this pipeline |
| `host/` | ARM64 encoder, host program, asset baker, checks and benchmarks |
| `tools/` | Capture, Python harness for CUDA and OptiX, parity checks and profilers |
| `results/` | Measurements quoted above |
| `build/` | Everything generated. Ignored by Git |

`scripts/`, `tools/pack_assets.py` and `tools/export_tour_and_baseline.mjs` come from an earlier attempt that emitted PTX from Python templates. Nothing here uses them.

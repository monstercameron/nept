"""Separate camera scheduling gains from solver gains with fixed trajectories."""
import json
from statistics import mean

import numpy as np
import torch
from PIL import Image

from adaptive import camera, compile_view
from cornell import Cornell, clock, display_rgb, network
from motion_model import OUT, load, prepare
from moving_objects import N, capture, make_lamp, lamp_position, solve
from selective import PathIndex, compile_index
from selective_bench import stats


@torch.no_grad()
def run():
    model = network()
    kernels, view = compile_index(), compile_view()
    jobs = {}
    methods = {"original": (0, 128), "tiny": (0, 128), "adaptive": (32, 256),
               "fast": (32, 128), "clean": (64, 256)}
    for key, (flat, spp) in methods.items():
        s = Cornell(8, 1024)
        s.setup()
        idx = PathIndex(s, kernels, [0, 1, 2, 3])
        lamp = make_lamp(s)
        initial = list(solve(s.transport, s.rho, s.e, model, 6))[-1]
        coeff = None if key == "original" else prepare(load(), s.rho)
        draw = camera(s, view, flat) if flat else None
        render, x = capture(s, model, lamp, spp, "all", initial, idx.update,
                            coefficients=coeff, camera=draw)
        jobs[key] = s, render, x, lamp
    quality = {k: [] for k in jobs}
    times = {k: [] for k in jobs}
    keys = list(jobs)
    # Independent camera scramble for the reference to avoid favoring methods
    # sharing the first samples. Same link cache and 24-iteration diffuse solve.
    s, _, _, lamp = jobs["original"]
    ref_samples = torch.quasirandom.SobolEngine(4, scramble=True, seed=5007).draw(4096).cuda()
    for i in range(1, N+1):
        images = {k: job[1](i) for k, job in jobs.items()}
        if i % 12 != 1 and i not in (24, 72, 144):
            continue
        ref = list(solve(s.transport, s.rho, lamp(lamp_position(i)), model, 24))[-1]
        same = camera(s, view, 128)(384, 128, ref/s.rho)
        original = s.render(384, 128, ref/s.rho)
        diff = (display_rgb(same).int()-display_rgb(original).int()).abs()
        print("uniform check", i, diff.max().item(), (diff > 1).sum().item(), flush=True)
        assert diff.max().item() <= 1
        sequence = s.sequence
        s.sequence = ref_samples
        target = display_rgb(s.render(384, 4096, ref/s.rho)).cpu().numpy()
        s.sequence = sequence
        if i == 25:
            Image.fromarray(target).save(OUT / "target4096.png")
        for key, (scene, _, x, _) in jobs.items():
            delta = images[key].astype(np.float32) - target
            quality[key].append(dict(frame=i, rgb_rmse=float(np.sqrt(np.mean(delta**2))),
                patch_pct=(100*(x-ref).norm()/ref.norm()).item()))
            if i == 25:
                Image.fromarray(images[key]).save(OUT / f"view_{key}.png")
    for key, rows in quality.items():
        print(key, "RMSE", mean(r["rgb_rmse"] for r in rows), flush=True)
    for i in range(1, 2*N+1):
        offset = i % len(keys)
        order = keys[offset:] + keys[:offset]
        for key in order if i <= N else reversed(order):
            start = clock()
            jobs[key][1](i)
            times[key].append(clock() - start)
        if i % N == 0:
            for key, (_, _, x, _) in jobs.items():
                error = (100*(x-ref).norm()/ref.norm()).item()
                assert error < 1, (key, error)
    summary = {}
    for key, rows in quality.items():
        summary[key] = dict(**stats(times[key]), mean_rgb_rmse=mean(r["rgb_rmse"] for r in rows))
        print(key, summary[key], flush=True)
    (OUT / "camera.json").write_text(json.dumps(dict(methods=methods, summary=summary,
            quality=quality, ms=times), indent=2, allow_nan=False))


if __name__ == "__main__":
    run()

"""Compare reflection reconstruction stages on identical moving frames at 768²."""
import json
from statistics import mean

import numpy as np
import torch
from PIL import Image

from adaptive import camera, compile_view
from cornell import Cornell, clock, display_rgb, network
from motion_model import load, prepare
from moving_objects import N, capture, make_lamp, lamp_position, solve
from reconstruct import OUT, SIZE, Reconstruction, compile_kernels
from selective import PathIndex, compile_index
from selective_bench import stats


def rms(array):
    return float(np.sqrt(np.mean(array**2)))


@torch.no_grad()
def run():
    model = network()
    kernels, view, recon = compile_index(), compile_view(), compile_kernels()
    jobs = {}
    settings = dict(adaptive=None, raw=dict(temporal=False, spatial=False),
                    spatial=dict(temporal=False), fixed=dict(fixed=80), steady=dict(boost=False),
                    temporal={})
    for key, options in settings.items():
        s = Cornell(8, 1024)
        s.setup()
        idx = PathIndex(s, kernels, [0, 1, 2, 3])
        lamp = make_lamp(s)
        initial = list(solve(s.transport, s.rho, s.e, model, 6))[-1]
        draw = camera(s, view) if options is None else Reconstruction(s, recon, **options)
        render, x = capture(s, model, lamp, 256, "all", initial, idx.update,
                            coefficients=prepare(load(), s.rho), camera=draw, size=SIZE)
        if options is not None:
            draw.reset()
        jobs[key] = s, render, x, lamp, draw
    quality = {k: [] for k in jobs}
    times = {k: [] for k in jobs}
    keys = list(jobs)
    s, _, _, lamp, _ = jobs["adaptive"]
    plan = jobs["temporal"][-1]
    ref_samples = torch.quasirandom.SobolEngine(4, scramble=True, seed=5007).draw(4096).cuda()
    reference_view = camera(s, view, 4096)
    old_errors, previous, prior_metal = {}, -2, None
    frames = {24,25,36,37,48,49,71,72,73,88,89,96,97,120,121,143,144}
    for i in range(1, N+1):
        images = {k: job[1](i) for k, job in jobs.items()}
        if i == 1:
            assert not plan.reuse.any()
        if i+1 in frames or i in frames:
            metal = (plan.tags != 0).cpu().numpy()
        if i in frames:
            e = lamp(lamp_position(i))
            ref = list(solve(s.transport, s.rho, e, model, 24))[-1]
            assert (s.rho*s.transport(e+ref)-ref).abs().max().item() < 2e-6
            sequence = s.sequence
            s.sequence = ref_samples
            target = display_rgb(reference_view(SIZE, 4096, ref/s.rho)).cpu().numpy()
            s.sequence = sequence
            rough = ((plan.tags>0)&(plan.tags!=3)).cpu().numpy()
            exposed = prior_metal & ~metal
            assert not plan.reuse[~torch.from_numpy(rough).cuda()].any()
            if i in (25,72,73):
                Image.fromarray(target).save(OUT/f"ref_{i}.png")
            for key, (scene, _, x, _, draw) in jobs.items():
                assert torch.equal(x, jobs["adaptive"][2])
                error = images[key].astype(np.float32)-target
                row = dict(frame=i, rmse=rms(error), rough=rms(error[rough]),
                           exposed=rms(error[exposed]) if exposed.any() else None)
                if i == previous+1:
                    row["change_rmse"] = rms((error-old_errors[key])[rough])
                old_errors[key] = error
                if key != "adaptive":
                    row["spp"] = draw.budget.float().mean().item()
                    row["reuse"] = float((draw.reuse.cpu().numpy()[rough]>0).mean())
                quality[key].append(row)
                if i in (25,72,73):
                    Image.fromarray(images[key]).save(OUT/f"{key}_{i}.png")
            previous = i
        if i+1 in frames:
            prior_metal = metal
    summary = {}
    for key, rows in quality.items():
        summary[key] = {k: mean(r[k] for r in rows if r.get(k) is not None)
                        for k in ("rmse","rough","change_rmse","exposed","spp","reuse")
                        if any(r.get(k) is not None for r in rows)}
        print(key, summary[key], flush=True)
    for i in range(1, 2*N+1):
        offset = i % len(keys)
        order = keys[offset:] + keys[:offset]
        for key in order if i <= N else reversed(order):
            start = clock()
            jobs[key][1](i)
            times[key].append(clock() - start)
    for key in keys:
        summary[key].update(stats(times[key]))
        print(key, summary[key]["fps"], summary[key]["p95_ms"], flush=True)
    (OUT/"run.json").write_text(json.dumps(dict(size=SIZE, settings=settings,
        summary=summary, quality=quality, ms=times), indent=2, allow_nan=False))


if __name__ == "__main__":
    run()

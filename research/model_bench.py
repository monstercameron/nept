"""Paired model and algorithm experiment on moving, held-out Cornell geometry."""
import json
from statistics import mean
import numpy as np
from PIL import Image
import torch

from cornell import Cornell, clock, display_rgb, network
from motion_model import OUT, load, prepare
from moving_objects import N, capture, make_lamp, lamp_position, solve
from selective import PathIndex, compile_index
from selective_bench import stats


@torch.no_grad()
def run():
    model = network()
    kernels = compile_index()
    jobs = {}
    detail = {}
    for name in ["original", "predict", "tiny8", "wide24", "lower", "higher"]:
        scene = Cornell(8, 1024)
        scene.setup()
        index = PathIndex(scene, kernels, [0, 1, 2, 3])
        lamp = make_lamp(scene)
        first = list(solve(scene.transport, scene.rho, scene.e, model, 6))[-1]
        coeff = None
        net = model
        if name == "predict":
            coeff = (1., 0., .8)
            net = None
        elif name != "original":
            net = load(24 if name == "wide24" else 8)
            coeff = prepare(net, scene.rho, {"lower": .7, "higher": .9}.get(name, .8))
        render, x = capture(scene, model, lamp, 128, "all", first, index.update,
                            coefficients=coeff)
        jobs[name] = (scene, render, x, lamp, first)
        detail[name] = dict(parameters=sum(p.numel() for p in net.parameters()) if net else 0)
        if net is not None and coeff is not None:
            detail[name]["coefficients"] = [c.flatten().tolist() for c in net(scene.rho)]
    quality = {key: [] for key in jobs}
    ms = {key: [] for key in jobs}
    keys = list(jobs)
    for i in range(1, N+1):
        images = {key: job[1](i) for key, job in jobs.items()}
        scene, _, _, lamp, _ = jobs["original"]
        e = lamp(lamp_position(i))
        ref = list(solve(scene.transport, scene.rho, e, model, 24))[-1]
        assert (scene.rho * scene.transport(e+ref) - ref).abs().max().item() < 2e-6
        target = display_rgb(scene.render(384, 128, ref/scene.rho)).cpu().numpy()
        for key, (s, _, x, _, _) in jobs.items():
            patch = (100*(x-ref).norm()/ref.norm()).item()
            delta = images[key].astype(np.float32) - target
            quality[key].append(dict(frame=i, patch_pct=patch,
                                     rgb_rmse=float(np.sqrt(np.mean(delta**2)))))
            if i in (1, 24, 25, 72):
                check = display_rgb(s.render(384, 128, x/s.rho)).cpu().numpy()
                assert np.array_equal(check, images[key])
                Image.fromarray(images[key]).save(OUT / f"{key}_{i}.png")
                Image.fromarray(target).save(OUT / f"reference_{i}.png")
    for key, (_, render, x, _, first) in jobs.items():
        x.copy_(first)
        if render.older is not None:
            render.older.copy_(first)
        rows = quality[key]
        detail[key].update(mean_patch_pct=mean(r["patch_pct"] for r in rows),
                           peak_patch_pct=max(r["patch_pct"] for r in rows),
                           mean_rgb_rmse=mean(r["rgb_rmse"] for r in rows))
        print(key, detail[key], flush=True)
    for i in range(1, 2*N+1):
        offset = i % len(keys)
        order = keys[offset:] + keys[:offset]
        for key in order if i <= N else reversed(order):
            start = clock()
            jobs[key][1](i)
            ms[key].append(clock() - start)
    for key in keys:
        detail[key].update(stats(ms[key]))
        print(key, detail[key]["fps"], flush=True)
    (OUT / "models.json").write_text(json.dumps(dict(summary=detail, quality=quality,
                    ms=ms), indent=2, allow_nan=False))


if __name__ == "__main__":
    run()

"""Held-out quality on the CPU: energy gap and image error after every step.

The reference image is used only in `score`. Problems are built from the noisy
samples alone, before the reference is loaded.
"""
import argparse
import json

import numpy as np

import native
from data import capture, error, problem
from native import config
from scenes import TEST, room

THRESHOLDS = (1e-1, 1e-2, 1e-3, 1e-4)
IMAGE = (.1, .01)


def scene(name):
    return TEST[name]() if name in TEST else room(int(name[4:]))


def reference(name, size, spp, on_gpu=False):
    """Two independent halves, so the reference's own noise can be reported."""
    path = native.WORK/f"ref_{name}_{size}_{spp}.npz"
    if not path.exists():
        s = scene(name)
        pos, nrm, _, _ = native.gbuffer(s, size, size)
        if on_gpu:
            import gpu
            import torch
            k, st = gpu.Kernels(names=["k_sample"]), gpu.scene_tensor(s)
            p, n = (torch.from_numpy(v).cuda() for v in (pos, nrm))
            half = [gpu.sample(k, st, p, n, spp//2, seed, False)[..., :3].cpu().numpy()/(spp//2) for seed in (901, 902)]
        else:
            half = [native.sample(s, pos, nrm, spp//2, seed, False)[..., :3]/(spp//2) for seed in (901, 902)]
        np.savez(path, a=half[0], b=half[1])
    d = np.load(path)
    return (d["a"]+d["b"])/2, d["a"], d["b"]


def methods():
    best = json.loads((native.HERE/"results"/"tune.json").read_text())["best"]
    out = dict(jacobi_pcg=(config("jacobi"), None))
    for k, v in best.items():
        c = dict(pre=v["pre"], post=v["post"], mix=v["mix"], scale=v["scale"])
        out[f"mg_{k}"] = (config(momentum=0, **c), None)          # plain cycles with a line search
        out[f"mgpcg_{k}"] = (config(**c), None)
    for f in sorted((native.HERE/"weights").glob("*.npy")):
        a = json.loads(f.with_suffix(".json").read_text())["args"]
        one = dict(min_size=2**30) if a.get("min_size", 0) > 2**20 else {}
        out[f.stem] = (config("net", **one, pre=a["pre"], history=int(not a["no_history"]), mix=a["mix"], scale=a["scale"]), np.load(f))
    return out


def reach(values, limit):
    hit = np.flatnonzero(np.asarray(values) <= limit)
    return int(hit[0]) if len(hit) else None


def run(name, size, spp, ref_spp, iters, on_gpu, seed=31, repeats=5):
    s = scene(name)
    prob, g = capture(s, size, size, spp, seed)
    exact = native.minimizer(prob)
    start = native.gap(prob, prob["P"], exact)
    fixed = problem(native.sample(s, g["pos"], g["nrm"], spp, seed, True), spp, weighting="fixed")
    plain = native.sample(s, g["pos"], g["nrm"], 5*spp, 77, False)[..., :3]/(5*spp)
    ref, a, b = reference(name, size, ref_spp, on_gpu)
    score = lambda x: error(x, ref, g)
    floor = score(exact)
    out = dict(scene=name, size=size, spp=spp, reference_spp=ref_spp, reference_noise_pct=error(a, b, g)/2,
               error_pct=dict(noisy_primal=score(prob["P"]), plain_same_paths=score(plain),
                              fixed_weights_converged=score(native.minimizer(fixed)), converged=floor),
               methods={})
    for m, (c, net) in methods().items():
        local = c.method == 0 or c.min_size > 2**20
        if m.startswith("mg_"):                       # same cycles without the previous move; tune.json covers them
            continue
        t = native.solve(prob, prob["P"], 3*iters if local else iters, c, net, trace=True)["trail"]
        gaps = [1.]+[native.gap(prob, x, exact)/start for x in t]
        errs = [score(prob["P"])]+[score(x) for x in t]
        k = int(np.argmin(errs))
        r = dict(gap=gaps, error_pct=errs,
                 steps_to_gap={str(v): reach(gaps, v) for v in THRESHOLDS},
                 # Steps until the image error is within 10% or 1% of the converged image's error.
                 steps_to_image={str(t): reach(errs, (1+t)*floor) for t in IMAGE},
                 best_image_step=k, best_error_pct=errs[k],
                 # Energy keeps falling, but the image is at least 1% worse than it was.
                 image_worsens=bool(errs[-1] > 1.01*errs[k]))
        n = r["steps_to_image"][str(IMAGE[0])]
        r["ms_to_image_10pct"] = n and float(np.median(
            [native.solve(prob, prob["P"], n, c, net)["ms"] for _ in range(repeats)]))
        out["methods"][m] = r
        print(f"  {m:14s} image 10%/1%:", *r["steps_to_image"].values(), "steps, gap 1e-3:", r["steps_to_gap"]["0.001"],
              "| error", *(f"{e:.2f}" for e in errs[1:6]), f"best {errs[k]:.2f} at {k}, last {errs[-1]:.2f}", "WORSENS" if r["image_worsens"] else "", flush=True)
    print(name, spp, "spp", {q: round(v, 2) for q, v in out["error_pct"].items()},
          "ref noise", round(out["reference_noise_pct"], 2), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["doorway", "spheres", "slats", "room1000", "room1001"])
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--spp", type=int, nargs="+", default=[4])
    ap.add_argument("--reference", type=int, default=2048)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--gpu-reference", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", default="quality")
    a = ap.parse_args()
    native.lib.set_threads(a.threads)
    rows = [run(n, a.size, s, a.reference, a.iters, a.gpu_reference, a.seed) for n in a.scenes for s in a.spp]
    (native.HERE/"results"/f"{a.out}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

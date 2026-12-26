"""GPU timing: path sampling and reconstruction, reported separately.

Quality at each step count is measured outside the timed region. Methods are
interleaved within every repeat so clock changes affect all of them alike.
"""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

import gpu
import native
from bench import methods, scene
from data import error, problem

# One-level steps are cheap, so those methods are allowed many more of them.
JACOBI = (1, 2, 4, 8, 12, 16, 20, 24, 32, 48)
LOCAL = (1, 2, 4, 6, 8, 10, 12, 16, 20, 24, 32)
MULTI = (1, 2, 3, 4, 5, 6, 8, 10)
INNER = 8


def agreement(k, name="spheres", size=64, spp=4):
    """GPU sampling and solving must match the CPU build before anything is timed."""
    s = scene(name)
    pos, nrm, _, _ = native.gbuffer(s, size, size)
    cpu = native.sample(s, pos, nrm, spp, 31, True)
    st = gpu.scene_tensor(s)
    gp, gn, _, _ = gpu.gbuffer(k, st, size, size)
    dev = gpu.sample(k, st, gp, gn, spp, 31, True).cpu().numpy()
    # Rays that graze an edge may differ in the last bit, so compare most pixels.
    same = np.mean(np.abs(dev[..., :3]-cpu[..., :3]).max(-1) < 1e-2*(1+np.abs(cpu[..., :3]).max(-1)))
    print("sampling agreement", same)
    assert same > .98
    return problem(cpu, spp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=["doorway"])
    ap.add_argument("--sizes", nargs="+", default=["512x512"])
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--reference", type=int, default=8192)
    ap.add_argument("--local-iters", type=int, default=32)
    ap.add_argument("--methods", nargs="+", default=["jacobi_pcg", "mgpcg_v02", "mgpcg_v11", "mgpcg_v22",
                                                     "const_v1", "net_v1", "net_v1_dist", "const_local", "net_local"])
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--out", default="gpu")
    a, begin = ap.parse_args(), perf_counter()
    todo = {m: v for m, v in methods().items() if m in a.methods}
    steps = {m: JACOBI if m == "jacobi_pcg" else tuple(i for i in LOCAL if i <= a.local_iters) if todo[m][0].min_size > 2**20 else MULTI for m in todo}
    plain = gpu.Kernels()
    nets = {m: gpu.Kernels(net, ["k_net"]).k["k_net"] for m, (c, net) in todo.items() if net is not None}
    print("compiled", round(perf_counter()-begin, 1), "s", flush=True)
    small, rows = agreement(plain), []

    def solver(m, w, h):
        k = gpu.Kernels.__new__(gpu.Kernels)
        k.k = dict(plain.k, **({"k_net": nets[m]} if m in nets else {}))
        return gpu.Solver(k, w, h, todo[m][0])

    for m, (c, net) in todo.items():
        g, x = solver(m, 64, 64).record(gpu.upload(small), 3)
        x.zero_()
        g.replay()
        x = x.cpu().numpy()
        y = native.solve(small, small["P"], 3, c, net)["x"]
        d = float(np.abs(x-y).max()/np.abs(y).max())
        print(f"agreement {m:14s} {d:.1e}")
        assert d < 5e-3, m

    for name, size in ((n, z) for n in a.scenes for z in a.sizes):
        w, h = map(int, size.split("x"))
        s = scene(name)
        st = gpu.scene_tensor(s)
        g = gpu.gbuffer(plain, st, w, h)
        draw = lambda spp, seed, grad: gpu.sample(plain, st, g[0], g[1], spp, seed, grad)
        clock = {}
        for key, args in dict(gradient_paths=(a.spp, 31, True), plain_same_paths=(5*a.spp, 77, False),
                              plain_same_spp=(a.spp, 77, False)).items():
            draw(*args)
            t = []
            for _ in range(7):
                t0 = gpu.sync()
                draw(*args)
                t.append(gpu.sync()-t0)
            clock[key] = median(t)
        prob = problem(draw(a.spp, 31, True).cpu().numpy(), a.spp)
        exact = native.minimizer(prob)
        dev, start = gpu.upload(prob), native.gap(prob, prob["P"], exact)
        solvers = {m: solver(m, w, h) for m in todo}
        graphs = {(m, n): solvers[m].record(dev, n) for m in todo for n in steps[m]}
        times = {k: [] for k in graphs}
        order = sorted(graphs, key=lambda k: (k[1], k[0]))
        for r in range(a.repeats+2):                      # the first two repeats are warm-up
            for k in (order if r % 2 else order[::-1]):
                t0 = gpu.sync()
                for _ in range(INNER):                    # single replays of 1-5 ms were too jittery
                    graphs[k][0].replay()
                t = (gpu.sync()-t0)/INNER
                if r > 1:
                    times[k].append(t)
        half = [draw(a.reference//2, seed, False)[..., :3].cpu().numpy()/(a.reference//2) for seed in (901, 902)]
        ref, look = (half[0]+half[1])/2, dict(albedo=g[2].cpu().numpy(), emit=g[3].cpu().numpy())
        flat = draw(5*a.spp, 77, False)[..., :3].cpu().numpy()/(5*a.spp)
        row = dict(scene=name, size=size, spp=a.spp, sampling_ms=clock, reference_spp=a.reference,
                   reference_noise_pct=error(*half, look)/2,
                   error_pct=dict(noisy_primal=error(prob["P"], ref, look), plain_same_paths=error(flat, ref, look),
                                  converged=error(exact, ref, look)), methods={})
        for m in todo:
            xs = []
            for n in steps[m]:
                graphs[m, n][0].replay()
                xs.append(graphs[m, n][1].cpu().numpy())
            row["methods"][m] = dict(
                steps=steps[m], ms=[median(times[m, n]) for n in steps[m]],
                ms_range=[(min(times[m, n]), max(times[m, n])) for n in steps[m]],
                gap=[native.gap(prob, x, exact)/start for x in xs],
                error_pct=[error(x, ref, look) for x in xs])
            v = row["methods"][m]
            n = next((i for i, e in enumerate(v["error_pct"]) if e <= 1.1*row["error_pct"]["converged"]), None)
            v["steps_to_10pct"], v["ms_to_10pct"] = (None, None) if n is None else (steps[m][n], v["ms"][n])
            print(f"{name} {size} {m:14s}", "MISS" if n is None else f"10% at step {steps[m][n]}, {v['ms'][n]:.2f} ms", "|",
                  *(f"{t:.2f}ms {e:.2f}%" for t, e in zip(v["ms"][:8], v["error_pct"])), flush=True)
        print(f"{perf_counter()-begin:.0f}s", name, size, "sampling ms", {q: round(t, 2) for q, t in clock.items()},
              "error", {q: round(e, 2) for q, e in row["error_pct"].items()},
              "ref noise", round(row["reference_noise_pct"], 2), flush=True)
        rows.append(row)
    (native.HERE/"results").mkdir(exist_ok=True)
    (native.HERE/"results"/f"{a.out}.json").write_text(json.dumps(
        dict(device=torch.cuda.get_device_name(), rows=rows), indent=1))


if __name__ == "__main__":
    main()

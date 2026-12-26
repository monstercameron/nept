"""Cost per step on the GPU, robust to clock changes.

The test GPU is power capped and its clock drifts, so raw times differ by 2x
between runs. Every measurement here is therefore sandwiched between runs of a
fixed 16-step Jacobi-PCG solve and stored as a ratio to it. Time is linear in
the step count, so two counts give setup and per-step cost.
"""
import argparse
import json
import random
from statistics import median
from time import perf_counter

import torch

import gpu
import native
from bench import methods, scene
from data import problem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", nargs="+", default=["512x512", "1920x1080"])
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--block", type=float, default=25, help="target milliseconds per timed block")
    a = ap.parse_args()
    begin, plain, rows = perf_counter(), gpu.Kernels(), []
    todo = {m: v for m, v in methods().items() if not m.startswith("mg_")}
    s = scene("doorway")
    st = gpu.scene_tensor(s)
    for size in a.sizes:
        w, h = map(int, size.split("x"))
        g = gpu.gbuffer(plain, st, w, h)
        draw = lambda spp, seed, grad: gpu.sample(plain, st, g[0], g[1], spp, seed, grad, chunk=spp)
        prob = gpu.upload(problem(draw(a.spp, 31, True).cpu().numpy(), a.spp))
        jobs, keep = {}, []
        for m, (c, net) in todo.items():
            k = gpu.Kernels(names=[])
            k.k = dict(plain.k, **({} if net is None else gpu.Kernels(net, ["k_net"]).k))
            sol = gpu.Solver(k, w, h, c)
            for n in (8, 32) if c.method == 0 or c.min_size > 2**20 else (2, 10):
                graph, x = sol.record(prob, n)
                keep.append((sol, x))
                jobs[m, n] = graph.replay
            if m == "jacobi_pcg":
                graph, x = sol.record(prob, 16)
                keep.append((sol, x))
                base = graph.replay
        jobs["sample gradient", a.spp] = lambda: draw(a.spp, 31, True)
        jobs["sample plain", a.spp] = lambda: draw(a.spp, 77, False)
        jobs["sample plain same paths", 5*a.spp] = lambda: draw(5*a.spp, 77, False)

        def block(f, n):
            t = gpu.sync()
            for _ in range(n):
                f()
            return (gpu.sync()-t)/n

        for f in (base, *jobs.values()):
            f()
        count = {k: max(1, round(a.block/block(f, 3))) for k, f in jobs.items()}
        nb, ratio, bases, rng = max(1, round(a.block/block(base, 6))), {k: [] for k in jobs}, [], random.Random(1)
        for _ in range(a.repeats):
            for k in rng.sample(list(jobs), len(jobs)):
                for _ in range(nb):
                    base()                                   # bring the clock up before timing
                p, t, q = block(base, nb), block(jobs[k], count[k]), block(base, nb)
                ratio[k].append(2*t/(p+q))
                bases += [p, q]
        unit, row = median(bases), dict(size=size, base_ms=median(bases), base_range=[min(bases), max(bases)], cost={})
        for k, v in ratio.items():
            v = sorted(v)
            row["cost"].setdefault(k[0], {})[str(k[1])] = dict(
                ratio=median(v), quartiles=[v[len(v)//4], v[-1-len(v)//4]], ms=median(v)*unit)
        for m, v in row["cost"].items():
            if m in todo:
                (n0, p), (n1, q) = ((int(n), t["ratio"]) for n, t in v.items())
                step = (q-p)/(n1-n0)
                v["step_ratio"], v["setup_ratio"] = step, p-n0*step
                print(f"{size} {m:12s} setup {(p-n0*step)*unit:5.2f} ms  step {step*unit:6.3f} ms  "
                      f"= {step*16:.2f} Jacobi steps", flush=True)
            else:
                print(size, m, *(f"{t['ms']:.2f} ms" for t in v.values()), flush=True)
        print(f"{perf_counter()-begin:.0f}s {size} 16-step Jacobi {unit:.2f} ms, range {min(bases):.2f}-{max(bases):.2f}",
              flush=True)
        rows.append(row)
        del jobs, keep, base
        torch.cuda.empty_cache()
    (native.HERE/"results"/f"gpu_cost_{a.sizes[0]}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()

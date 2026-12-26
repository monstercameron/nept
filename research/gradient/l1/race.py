"""Actual GPU time against image error and against distance from the L1 minimum.

    python race.py doorway                    about a minute at 512x512
    python race.py doorway --size 1920x1080   report apart from the 512 results

The GPU clock drifts, so each timing is a ratio to a fixed solve run just before
and after it, as in the parent study. Run nothing else on the machine.

Equal time counts sampling too: every robust result is compared with the best
variance-weighted L2 result of the same or lower total time, where L2 may spend
the time on more steps or on more samples per pixel.
"""
import argparse
import json
import random
from statistics import median

import torch

import robust
import cases
import gpu
import gpu_l1
import native
from bench import scene

L2_STEPS = (1, 2, 3, 4, 6, 8, 12)


def ladder(steps, delta, outers):
    """A short L2 start, then `outers` reweightings of `steps` cycles each."""
    return ("irls", ((2, None),)+((steps, delta),)*outers)


def published(unit, outers=20, steps=50):
    """The default L1 schedule of the public solver. Used with diagonal scaling, which that solver lacks."""
    return ("irls", ((steps, None),)+tuple((steps, max(.05*.5**k, 1e-6)*unit) for k in range(outers-1)))


def plans(uf, uv, delta, kappa, omega):
    """name -> (weights, solver, plan)."""
    out = {("variance L2", n): ("variance", "mg", ("irls", ((n, None),))) for n in L2_STEPS}
    out.update({("variance L2 Jacobi", n): ("variance", "jacobi", ("irls", ((n, None),))) for n in (8, 16, 24, 32)})
    for n in (1, 2, 4, 8):
        out["variance robust", n] = "variance", "mg", ladder(1, delta*uv, n)
        out["fixed L1 multigrid", n] = "fixed", "mg", ladder(1, 1e-3*uf, n)
        out["fixed L1 splitting", n] = "fixed", "mg", ("admm", n, 1, kappa*uf, 2)
    for n in (32, 128, 512):
        out["fixed L1 primal-dual", n] = "fixed", "mg", ("pdhg", n, omega/uf)
    out["fixed L1 published schedule", 20] = "fixed", "jacobi", published(uf)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--size", default="512x512")
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--extra", type=int, default=4, help="more samples per pixel that L2 may buy")
    ap.add_argument("--seed", type=int, default=31)
    ap.add_argument("--reference", type=int, default=16384)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--block", type=float, default=15, help="target milliseconds per timed block")
    ap.add_argument("--delta", type=float, default=1., help="pseudo-Huber threshold in sigmas; pick on training rooms")
    ap.add_argument("--kappa", type=float, default=.05)
    ap.add_argument("--omega", type=float, default=10.)
    a = ap.parse_args()
    w, h = map(int, a.size.split("x"))
    k, s = gpu_l1.kernels(), scene(a.scene)
    st, look = gpu.scene_tensor(s), dict(zip(("pos", "nrm", "albedo", "emit"), native.gbuffer(s, w, h)))
    pos, nrm = (torch.from_numpy(look[n]).cuda() for n in ("pos", "nrm"))
    draw = lambda spp: gpu.sample(k, st, pos, nrm, spp, a.seed, True, chunk=spp)
    ref, half_a, half_b = cases.reference(a.scene, w, h, a.reference)
    solver = dict(mg=gpu_l1.Robust(k, w, h), jacobi=gpu_l1.Robust(k, w, h, native.config("jacobi")))

    tally = draw(a.spp).cpu().numpy()
    fix, uf = cases.fixed(tally, a.spp)
    var, uv, _ = cases.weighted(tally, a.spp)
    prob = dict(fixed=fix, variance=var)
    dev = {n: gpu.upload(p) for n, p in prob.items()}
    jobs = {}                                                     # key -> (replay, image, weights, spp)
    for key, (weights, sol, plan) in plans(uf, uv, a.delta, a.kappa, a.omega).items():
        g, x = solver[sol].record(dev[weights], plan)
        jobs[(*key, a.spp)] = g, x, weights, a.spp
    more = {}
    for spp in range(a.spp+1, a.spp+a.extra+1):
        more[spp] = gpu.upload(cases.weighted(draw(spp).cpu().numpy(), spp)[0])
        for n in L2_STEPS:
            g, x = solver["mg"].record(more[spp], ("irls", ((n, None),)))
            jobs["variance L2", n, spp] = g, x, "variance", spp

    # Quality, outside the timed region. The two minima of the L1 energies come from the slow CPU solver.
    best = {}
    for name, p, unit in (("fixed", fix, uf), ("variance", var, uv)):
        x = robust.optimum(p, 1e-3*unit, unit, outers=12)
        e = robust.energy(p, x, 1e-3*unit)
        best[name] = dict(l1=robust.energy(p, x, 0), start=robust.energy(p, p["P"], 0), score=cases.score(x, ref, look),
                          gap_bound=(e-robust.lower_bound(p, x, 1e-3*unit))/e)
    rows = []
    for key, (g, x, weights, spp) in jobs.items():
        g.replay()
        y = x.cpu().numpy()
        r = dict(method=key[0], n=key[1], spp=spp, weights=weights, **cases.score(y, ref, look))
        if spp == a.spp:                                          # solver residual, separate from image error
            m = best[weights]
            r["l1_gap"] = (robust.energy(prob[weights], y, 0)-m["l1"])/(m["start"]-m["l1"])
        rows.append(r)

    # Timing.
    base_graph, _ = solver["jacobi"].record(dev["variance"], ("irls", ((16, None),)))
    base = base_graph.replay

    def block(f, n):
        t = gpu.sync()
        for _ in range(n):
            f()
        return (gpu.sync()-t)/n

    # A graph replays into buffers its solver shares, which is fine for timing.
    work = {i: g.replay for i, (g, *_) in enumerate(jobs.values())}
    counts = range(a.spp, a.spp+a.extra+1)
    work.update({("sample", n): (lambda n=n: draw(n)) for n in counts})
    for f in (base, *work.values()):
        f()
    count = {i: max(1, round(a.block/block(f, 1))) for i, f in work.items()}
    nb, ratio, seen, rng = max(1, round(a.block/2/block(base, 4))), {i: [] for i in work}, [], random.Random(1)
    for _ in range(a.repeats):
        for i in rng.sample(list(work), len(work)):
            before, t, after = block(base, nb), block(work[i], count[i]), block(base, nb)
            ratio[i].append(2*t/(before+after))
            seen += [before, after]
    unit_ms = median(seen)
    ms = {i: median(v)*unit_ms for i, v in ratio.items()}
    for i, r in enumerate(rows):
        v = sorted(ratio[i])
        r["solve_ms"], r["solve_ms_quartiles"] = ms[i], [v[len(v)//4]*unit_ms, v[-1-len(v)//4]*unit_ms]
        r["total_ms"] = ms[i]+ms["sample", r["spp"]]

    l2 = [r for r in rows if r["method"].startswith("variance L2")]
    for r in rows:
        rival = min((q for q in l2 if q["total_ms"] <= r["total_ms"]), key=lambda q: q["error"], default=None)
        if rival and r not in l2:
            r["equal_time_l2"] = {n: rival[n] for n in ("method", "n", "spp", "error", "brightness", "total_ms")}
        print(f"{r['method']:28s} n={r['n']:<4d} spp {r['spp']} solve {r['solve_ms']:7.2f} total {r['total_ms']:7.2f} ms"
              f"  error {r['error']:5.2f}  brightness {r['brightness']:+5.2f}  p99.9 {r['p999']:6.1f}"
              + (f"  L1 gap {r['l1_gap']:.1e}" if "l1_gap" in r else "")
              + (f"  | L2 at equal time {rival['error']:.2f} ({rival['spp']} spp)" if "equal_time_l2" in r else ""))
    print("L1 minima:", {n: (round(b["score"]["error"], 2), f"{b['gap_bound']:.1e}") for n, b in best.items()},
          "base ms", round(unit_ms, 2), "range", round(min(seen), 2), round(max(seen), 2))
    out = native.HERE/"l1"/"results"
    out.mkdir(exist_ok=True)
    (out/f"race_{a.scene}_{a.size}_{a.spp}spp.json").write_text(json.dumps(dict(
        device=torch.cuda.get_device_name(), args=vars(a), reference_noise=cases.score(half_a, half_b, look)["error"]/2,
        base_ms=unit_ms, base_range=[min(seen), max(seen)], minima=best, rows=rows,
        sampling_ms={n: ms["sample", n] for n in counts}), indent=1))


if __name__ == "__main__":
    main()

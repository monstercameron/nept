"""Which objective is better, ignoring time. Every objective is solved close to its minimum on the CPU.

    python quality.py syn_outliers            one case per process, about a minute each
    python quality.py doorway --history

Tune only on synthetic cases and on training rooms (room1 to room999).
"""
import argparse
import json
from time import perf_counter

import numpy as np

import robust
import cases
import native

DELTAS = (.03, .3, 1., 3.)                                        # in units of a one-sigma residual


def objectives(tally, spp):
    """name -> (problem, unit, delta). delta None is L2; .03 is close to L1."""
    f, uf = cases.fixed(tally, spp)
    v, uv, info = cases.weighted(tally, spp)
    out = {"fixed L2": (f, uf, None), "fixed L1": (f, uf, 1e-3*uf), "variance L2": (v, uv, None)}
    out.update({f"variance d={d:g}": (v, uv, d*uv) for d in DELTAS})
    return out, v, uv, info


def run(name, size, spp, seed, ref_spp, history, cap):
    if name.startswith("syn_"):
        assert not history
        tally, ref, look = cases.synthetic(name[4:], size, spp, seed)
        noise = 0.
    else:
        tally, look = cases.rendered(name, size, size, spp, seed)
        ref, a, b = cases.reference(name, size, size, ref_spp)
        noise = cases.score(a, b, look)["error"]/2
    todo, v, uv, info = objectives(tally, spp)
    stale = None
    if history:
        h, stale = cases.add_history(name, size, size, v, info, look, seed, cap=cap)
        todo = {"variance L2, no history": (v, uv, None), "history L2": (h, uv, None)}
        todo.update({f"history d={d:g}": (h, uv, d*uv) for d in DELTAS})
    rows = {"input": cases.score(v["P"], ref, look, stale)}
    for key, (p, unit, delta) in todo.items():
        t = perf_counter()
        x = robust.irls(p, [(20, None)]) if delta is None else robust.optimum(p, delta, unit, outers=15)
        rows[key] = cases.score(x, ref, look, stale)
        if delta and "H" not in p:
            e = robust.energy(p, x, delta)
            rows[key]["energy_gap_bound"] = (e-robust.lower_bound(p, x, delta))/e
        rows[key]["seconds"] = perf_counter()-t
    # Headroom test, not a method: weights read off the reference, then a single L2 solve.
    # A learned weight predictor cannot be expected to do better than this.
    for d in (.3, 1.):
        q = robust.reweight(v, ref.astype(np.float32), d*uv)
        rows[f"oracle weights d={d:g}"] = cases.score(robust.irls(q, [(20, None)]), ref, look, stale)
    return dict(case=name, synthetic=name.startswith("syn_"), size=size, spp=spp, seed=seed, history=history, cap=cap,
                reference_noise=noise, rows=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--spp", type=int, default=4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[31, 32, 33])
    ap.add_argument("--reference", type=int, default=16384)
    ap.add_argument("--history", action="store_true")
    ap.add_argument("--cap", type=float, help="limit history weight to this multiple of the new weight")
    a = ap.parse_args()
    runs = []
    for seed in a.seeds:
        runs.append(run(a.case, a.size, a.spp, seed, a.reference, a.history, a.cap))
        print(f"{a.case} {a.size} {a.spp} spp seed {seed}, reference noise {runs[-1]['reference_noise']:.2f}%")
        for k, r in runs[-1]["rows"].items():
            print(f"  {k:24s}", *(f"{n} {r[n]:.2f}" for n in
                  ("error", "brightness", "p999", "thin_error", "thin_contrast", "missing_history_error") if n in r),
                  f"gap<{r['energy_gap_bound']:.1e}" if "energy_gap_bound" in r else "", flush=True)
    out = native.HERE/"l1"/"results"
    out.mkdir(exist_ok=True)
    tag = f"{a.case}_{a.size}_{a.spp}spp"+(f"_history_cap{a.cap or 0:g}" if a.history else "")
    (out/f"quality_{tag}.json").write_text(json.dumps(runs, indent=1))


if __name__ == "__main__":
    main()

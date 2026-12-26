"""Held-out comparison at matched success. Usage: bench.py SCENE [SEED_OF_WEIGHTS] [ARM,ARM...]

Learned arms get their own tuning on the same tuning problems the classical arms used. The test problems
have new surfaces, endpoints and random seeds. Families 'choppy' and 'hammered' were never trained on.
"""
import json
import sys
import time

import numpy as np
import torch

from classical import OUT, SMS, label
from model import Gradient, Vertex
from scenes import HARD, Discovery, cfg, classify, costs, problems, reference, run

LEARNED = ("seed", "local", "step")


def load(arm, seed):
    from scenes import HERE
    net = Gradient(16 if arm == "grad16" else 64) if arm.startswith("grad") else Vertex(32, arm == "seed")
    net.load_state_dict(torch.load(HERE / "weights" / f"{arm}_{seed}.pt", weights_only=True))
    return net.native()


def measure(p, R, arms, tries, repeats, nets):
    """Quality from one full run, time from `repeats` short runs in rotating order. Same random numbers."""
    has, times, rows = R.count > 0, {a: [] for a in arms}, {}
    order = list(arms)
    for r in range(repeats):
        for a in order[r % len(order):] + order[:r % len(order)]:
            c, arm = arms[a]
            m = tries if a not in rows else max(20, tries // 5)
            X, ok, ct, ns = run(p, cfg(**c), m, np.random.default_rng(17), nets[arm][0] if arm else None)
            if r or repeats == 1:
                times[a].append(ns / ok.size / 1e3)
            if a not in rows:
                code, P, W, _ = classify(p, X, ok)
                rows[a] = dict(d=Discovery(R.ids(code, P), R, p["g"]), valid=float((code[has] == 0).mean()),
                               branch=float((code == 2).mean()), occluded=float((code == 3).mean()),
                               fail=float((code == 9).mean()), iters=float(ct[3] / ok.size), evals=float((ct[0] + ct[1]) / ok.size))
    for a in arms:
        rows[a].update(us=float(np.median(times[a])), us_min=float(min(times[a])), us_all=[round(t, 3) for t in times[a]], cfg=arms[a][0], net=arms[a][1])
    return rows


def finish(rows, base, rng, boots=200):
    b, out = rows[base], {}
    groups = np.unique(b["d"].g)
    member = [np.nonzero(b["d"].g == g)[0] for g in groups]
    draws = [np.concatenate([member[j] for j in rng.integers(len(groups), size=len(groups))]) for _ in range(boots)]
    ref = [b["us"] * b["d"].tries(.9, pick=q) for q in draws]
    for a, r in rows.items():
        d = r.pop("d") if a != base else r["d"]
        m = d.tries(.9)
        q = {k: v for k, v in r.items() if k != "d"}
        q.update(us_per_valid=r["us"] / max(r["valid"], 1e-9), tries90=m, evals90=m * r["evals"], t90_fastest_run=r["us_min"] * m, t50=r["us"] * d.tries(.5), t90=r["us"] * m,
                 bright90=r["us"] * d.tries(.9, True))
        ratio = sorted(r["us"] * d.tries(.9, pick=x) / y if np.isfinite(y) else float("nan") for x, y in zip(draws, ref))
        known = not np.isnan(ratio).any()  # resampled surfaces; timing noise is shown by the identical-settings pair
        q["t90_ratio"] = [ratio[int(f * (boots - 1))] if known else float("nan") for f in (.025, .5, .975)]
        out[a] = q
    m, o = out[base]["tries90"], out[base]
    for a, q in out.items():  # extra us per surface evaluation at which arm a would tie the best classical arm
        gap, saved = q["t90"] - o["t90"], m * o["evals"] - q["tries90"] * q["evals"]
        q["break_even_us_per_eval"] = float(gap / saved) if gap > 0 and saved > 0 else (0. if gap <= 0 else None)
    return out


def main(name, seed, LEARNED):
    t0 = time.time()
    torch.set_num_threads(1)
    tuned = json.loads((OUT / f"classical_{name}.json").read_text())
    nets, tries = {a: load(a, seed) for a in LEARNED}, 600 if name in HARD else 200
    best = {k: v["cfg"] for k, v in tuned["best"].items()}
    p = problems(name, 16, 3, 1000)
    R, _ = reference(p, 1000)
    pick, grid = {}, {}
    for arm in LEARNED:
        if arm.startswith("grad"):
            for steps in (8, 16, 24):
                for hand in (.3, .1, .03):
                    for j in (0, .1, .35):
                        c = dict(solver=best["discover"]["solver"], maxit=8, seed=1 if j else 0, jitter=j or .2, net_steps=steps, handover=hand)
                        grid[f"{arm}/{steps}/{hand}/{label(dict(c, constraint=0))}"] = (c, arm)
            continue
        for it in (6, 12):
            for steps in (1, 2):
                for j in (0, .1, .2, .35):
                    c = dict(solver=best["discover"]["solver"], maxit=it, seed=1 if j else 0, jitter=j or .2, net_steps=steps)
                    grid[f"{arm}/{steps}/{label(dict(c, constraint=0))}"] = (c, arm)
    rows = measure(p, R, grid, tries // 2, 1, nets)
    for arm in LEARNED:
        mine = [a for a in grid if grid[a][1] == arm]
        pick[arm] = min(mine, key=lambda a: (rows[a]["us"] * rows[a]["d"].tries(.9), rows[a]["us"] / max(rows[a]["valid"], 1e-9)))
    arms = {"SMS defaults": (dict(SMS, seed=2) if p["k"] > 1 else SMS, None),
            "classical, fewest us per path": (best["solve"], None), "classical, fastest discovery": (best["discover"], None)}
    for arm in LEARNED:
        c = grid[pick[arm]][0]
        arms[f"learned {arm}"] = (c, arm)
        arms[f"same start, no {arm} network"] = (dict(c, net_steps=0), None)
    if any(a.startswith("grad") for a in LEARNED):  # uniform random starts, where this optimizer converged best
        arms["random starts, capped Newton"] = (dict(solver=0, maxit=32, cap=.35), None)
        arms["random starts, backtracking"] = (dict(solver=1, maxit=20), None)
        for arm in LEARNED:
            arms[f"random starts, {arm} + Newton"] = (dict(solver=0, maxit=8, net_steps=32, handover=.1), arm)
    arms["identical settings (noise check)"] = (dict(arms[f"same start, no {LEARNED[0]} network"][0]), None)
    result = dict(scene=name, weights=seed, picked=pick, tries=tries, families={})
    X = np.random.default_rng(3).uniform(-.5, .5, 2 * p["k"])
    result["ns"] = {a: costs(p, X, nets[a][0]).round(1).tolist() for a in LEARNED}
    print(name, "ns: slope, +curvature, Newton iteration, SMS iteration, network", result["ns"], flush=True)
    for family in ("ripple", "choppy", "hammered"):
        q = problems(name, 20, 3, 5000, family)
        R, new = reference(q, 1000)
        rows = finish(measure(q, R, arms, tries, 21 if len(arms) < 8 else 11, nets), "classical, fastest discovery", np.random.default_rng(1))
        result["families"][family] = dict(roots=R.count.tolist(), new=new, arms=rows)
        print(f"\n{name}/{family}: {int((R.count > 0).sum())}/{q['n']} problems with paths, mean {R.count.mean():.1f}, max {R.count.max()}")
        print(f"{'arm':34s}{'us/try':>7}{'valid%':>7}{'us/valid':>9}{'iter':>6}{'eval':>6}{'t50':>8}{'t90':>9}{'eval90':>8}  t90 vs classical (95%)  tie at us/eval")
        for a, r in rows.items():
            lo, md, hi = r["t90_ratio"]
            be = r["break_even_us_per_eval"]
            print(f"{a:34s}{r['us']:7.2f}{100 * r['valid']:7.1f}{r['us_per_valid']:9.2f}{r['iters']:6.1f}{r['evals']:6.1f}{r['t50']:8.1f}{r['t90']:9.1f}"
                  f"{r['evals90']:8.0f}  {md:5.2f} [{lo:.2f}, {hi:.2f}]  {'never' if be is None else f'{be:.2f}'}", flush=True)
    (OUT / f"bench_{name}_{seed}{'' if len(LEARNED) == 3 else '_' + '_'.join(LEARNED)}.json").write_text(json.dumps(result, indent=1))
    print(f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0, sys.argv[3].split(",") if len(sys.argv) > 3 else LEARNED)

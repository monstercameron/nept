"""Tunes the classical arms on problems that no other script uses.

Usage: classical.py SCENE [TRIES]. Writes .research/manifold/classical_SCENE.json with every arm and the
two winners: `solve` (least time per valid path) and `discover` (least time to 90% of known paths).
"""
import itertools
import json
import sys
import time

import numpy as np

from scenes import HARD, ROOT, Discovery, cfg, classify, problems, reference, run

SOLVER, KIND = ("newton", "backtrack", "lm"), ("fermat", "halfvec", "angle")
OUT = ROOT / ".research" / "manifold"


def label(c):
    s = f"{SOLVER[c['solver']]}/{KIND[c['constraint']]}/it{c['maxit']}"
    s += f"/cap{c['cap']}" if c.get("cap") else ""
    s += ("/uniform", f"/macro{c.get('jitter')}", "/traced")[c.get("seed", 0)]
    return s + (f"/screen{c['screen']}" if c.get("screen", 1) > 1 else "")


SMS = dict(solver=0, constraint=2, maxit=20, seed=0)  # published defaults; chains use traced seeds


def main(name, tries):
    t0 = time.time()
    p = problems(name, 16, 3, 1000)
    R, new = reference(p, 1500)
    has = R.count > 0
    print(f"{name}: {has.sum()}/{p['n']} problems with paths, median {np.median(R.count[has])}, max {R.count.max()}, "
          f"new per reference arm {new}, {time.time() - t0:.0f}s", flush=True)
    rows, seen = [], set()

    def test(**c):
        if label(c) in seen:
            return
        seen.add(label(c))
        rng, ns = np.random.default_rng(5), []
        for _ in range(3):  # repeats guard the ranking against timing noise
            X, ok, ct, t = run(p, cfg(**c), tries // 2 if _ else tries, np.random.default_rng(5))
            ns.append(t / X.shape[0] / X.shape[1] / 1e3)
            if not _:
                keep = X, ok, ct
        X, ok, ct = keep
        code, P, W, _a = classify(p, X, ok)
        f = Discovery(R.ids(code, P), R, p["g"])
        us, good = float(np.median(ns)), float((code[has] == 0).mean())
        rows.append(dict(label=label(c), cfg=c, us=us, valid=good, us_per_valid=us / max(good, 1e-9),
                         branch=float((code == 2).mean()), occluded=float((code == 3).mean()), fail=float((code == 9).mean()),
                         t50=us * f.tries(.5), t90=us * f.tries(.9), s90=us * f.tries(.9, True), final=f.curve(tries),
                         iters=float(ct[3] / code.size), evals=float((ct[0] + ct[1]) / code.size)))

    for s, k, it in itertools.product((0, 1, 2), (0, 1, 2), (8, 20)):
        test(solver=s, constraint=k, maxit=it, seed=0)
    top = []
    for r in sorted(rows, key=lambda r: r["t90"]) + sorted(rows, key=lambda r: r["us_per_valid"]):
        c = {q: r["cfg"][q] for q in ("solver", "constraint")}
        if c not in top:
            top.append(c)
    for c, it in itertools.product(top[:2], (6, 12)):
        for j in (.05, .1, .2, .35, .6):
            test(**c, maxit=it, seed=1, jitter=j)
        test(**c, maxit=it, seed=1, jitter=.2, screen=4)
        test(**c, maxit=it, seed=1, jitter=.2, cap=.2)
        test(**c, maxit=it, seed=0, cap=.2)
        test(**c, maxit=it, seed=0, screen=4)
        if p["k"] > 1:
            test(**c, maxit=it, seed=2)
    if p["k"] > 1:
        test(**dict(SMS, seed=2))
    best = {"solve": min(rows, key=lambda r: r["us_per_valid"]), "discover": min(rows, key=lambda r: (r["t90"], r["t50"]))}
    show = sorted(rows, key=lambda r: r["t90"])[:8] + [best["solve"]] + [r for r in rows if r["cfg"]["constraint"] == 2 and r["cfg"]["maxit"] == 20 and not r["cfg"]["solver"]]
    print(f"{'arm':44s}{'us/try':>7}{'valid%':>7}{'us/valid':>9}{'branch%':>8}{'occl%':>6}{'iter':>6}{'eval':>6}{'t50us':>8}{'t90us':>9}{'final':>6}")
    for r in show:
        print(f"{r['label']:44s}{r['us']:7.2f}{100 * r['valid']:7.1f}{r['us_per_valid']:9.2f}{100 * r['branch']:8.2f}{100 * r['occluded']:6.2f}"
              f"{r['iters']:6.1f}{r['evals']:6.1f}{r['t50']:8.1f}{r['t90']:9.1f}{r['final']:6.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"classical_{name}.json").write_text(json.dumps(
        dict(scene=name, tries=tries, roots=R.count.tolist(), best=best, rows=rows), indent=1))
    print(f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else (800 if sys.argv[1] in HARD else 300))

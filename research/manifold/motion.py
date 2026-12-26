"""Moving light: follow known paths from frame to frame. Usage: motion.py SCENE [SPEED] [SEED_OF_WEIGHTS] [ARM,ARM...]

The classical warm start is last frame's path. Its first Newton step already is the implicit-function
prediction of how the path slides when the light moves. Tracking alone cannot find paths that appear at a
caustic fold, so every arm is also run with a few fresh starts per frame. Recall is measured against an
independent reference solved from scratch in every frame.
"""
import json
import sys
import time

import numpy as np
import torch

from bench import load
from classical import OUT
from scenes import Roots, cfg, classify, problems, reference, run

FRAMES, GEO, PER = 24, 8, 2


def frame(p, L):
    return dict(p, L=L)


def track(p, lights, refs, solver, fresh, net, steps, rng, keep=True):
    """Returns recall per frame, us per problem and frame, share of tracked paths lost, and invalid share."""
    n, N = p["n"], 2 * p["k"]
    held = [np.array(x).reshape(-1, N) for x in refs[0].x]  # frame 0 is given to every arm
    recall, ns, lost, total, births, caught = [], 0, 0, 0, 0, 0
    for f in range(1, len(lights)):
        q, found = frame(p, lights[f]), Roots(n)
        if keep and sum(map(len, held)):
            i = np.repeat(np.arange(n), [len(h) for h in held])
            r = dict(q, n=len(i), g=q["g"][i], D=q["D"][i], L=q["L"][i])
            c = dict(solver, seed=3, net_steps=steps if net else 0)
            X, ok, _, t = run(r, cfg(**c), 1, net=net, given=np.concatenate(held)[:, None])
            ns += t
            code, P, W, _ = classify(r, X, ok)
            # A tracked path is lost if it ends on no valid path or on one another track already holds.
            for a, b in enumerate(i):
                before = len(found.x[b])
                if code[a, 0] == 0 and not any(np.abs(P[a, 0] - y).max() < 1e-4 for y in found.x[b]):
                    found.x[b].append(P[a, 0]); found.w[b].append(W[a, 0])
                lost += len(found.x[b]) == before
            total += len(i)
        if fresh:
            X, ok, _, t = run(q, cfg(**solver), fresh, rng)
            ns += t
            code, P, W, _ = classify(q, X, ok)
            found.add(code, P, W)
        held = [np.array(x).reshape(-1, N) for x in found.x]
        hit = [sum(any(np.abs(x - y).max() < 1e-3 for y in found.x[b]) for x in refs[f].x[b]) for b in range(n)]
        recall.append(sum(hit) / max(1, refs[f].count.sum()))
    return dict(recall=[round(float(r), 4) for r in recall], mean=float(np.mean(recall)), last=float(recall[-1]),
                us=ns / 1e3 / n / (len(lights) - 1), lost=lost / max(1, total))


def main(name, speed, seed, chosen):
    t0 = time.time()
    torch.set_num_threads(1)
    p, rng = problems(name, GEO, PER, 9000), np.random.default_rng(40)
    heading = rng.uniform(0, 2 * np.pi, p["n"])
    start = p["L"].copy()
    start[:, :2] *= .5
    move = speed * np.column_stack([np.cos(heading), np.sin(heading), 0 * heading])
    lights = [start + f * move for f in range(FRAMES)]
    refs = [reference(frame(p, L), 500, 60 + f)[0] for f, L in enumerate(lights)]
    counts = np.array([r.count for r in refs])
    print(f"{name} speed {speed}/frame: {counts.mean():.2f} paths per problem, {np.abs(np.diff(counts, axis=0)).sum()} births or deaths, "
          f"reference {time.time() - t0:.0f}s", flush=True)
    best = json.loads((OUT / f"classical_{name}.json").read_text())["best"]["discover"]["cfg"]
    warm, rows = dict(best, maxit=12), {}
    nets = {a: load(a, seed) for a in chosen}

    def repeat(*a, **k):  # identical work five times; report the median time and its range
        r = [track(p, lights, refs, warm, *a, np.random.default_rng(8), **k) for _ in range(5)]
        t = sorted(q["us"] for q in r)
        return dict(r[0], us=t[2], us_range=[t[0], t[-1]])

    for fresh in (0, 2, 8):
        arms = {"last frame's paths, classical": (None, 0)} | {f"last frame's paths, learned {a}": (nets[a][0], 1) for a in nets}
        for a, (net, steps) in arms.items():
            rows[f"{a}, {fresh} fresh"] = repeat(fresh, net, steps)
    for fresh in (2, 8, 32):
        rows[f"no reuse, {fresh} fresh"] = repeat(fresh, None, 0, keep=False)
    print(f"{'arm':44s}{'recall':>8}{'last':>7}{'lost/frame':>11}{'us/frame':>9}  range")
    for a, r in rows.items():
        print(f"{a:44s}{100 * r['mean']:7.1f}%{100 * r['last']:6.1f}%{100 * r['lost']:10.2f}%{r['us']:9.2f}  {r['us_range'][0]:.2f} to {r['us_range'][1]:.2f}")
    (OUT / f"motion_{name}_{speed}_{seed}.json").write_text(json.dumps(
        dict(scene=name, speed=speed, weights=seed, counts=counts.tolist(), arms=rows), indent=1))
    print(f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else .05, int(sys.argv[3]) if len(sys.argv) > 3 else 0,
         sys.argv[4].split(",") if len(sys.argv) > 4 else ("seed", "local", "step"))

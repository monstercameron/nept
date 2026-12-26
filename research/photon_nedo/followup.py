"""Added after seeing results/first.json. Checks two weak spots of that run; it cannot change its verdict.

1. The classical step and the network length `rho` were best at the end of their ranges. Who wins with wider ranges?
2. Every arm chose the least motion it was offered for images. How does image error change with more motion?
"""
import json

import run  # first: limits NumPy to one thread
import numpy as np

from photons import FRAME, HERE, base, image, solve, water
from run import FRESH, KERNELS, MARKS, TUNE, step, wins

WIDE = dict(classic=[(a, b) for a in (1., 1.5, 2., 3., 4., 6.) for b in (0., .6, .8, .9)],
            nedo=[(r,) for r in (.00075, .0015, .003, .006)])
log = lambda r, t: float(np.log(r[t][1]))
first = json.loads((HERE / "results" / "first.json").read_text(encoding="utf8"))
tune, fresh = [water(*s) for s in TUNE], [water(*s) for s in FRESH]

out = dict(classic={}, nedo={}, images=[])
for arm, options in WIDE.items():
    tried = [[solve(p, step(arm, o), MARKS) for p in tune] for o in options]
    means = {t: [np.mean([log(r, t) for r in scenes]) for scenes in tried] for t in MARKS}
    pick = {t: int(np.argmin(means[t])) for t in MARKS}
    done = {k: [solve(p, step(arm, options[k]), MARKS) for p in fresh] for k in set(pick.values())}
    for t, k in pick.items():
        out[arm][t] = dict(option=options[k], tuning=float(np.exp(means[t][k])), remaining=[float(r[t][1]) for r in done[k]])
classic, network = ({t: np.log(x["remaining"]) for t, x in out[arm].items()} for arm in WIDE)
out["classic_better_at_equal_steps"] = {t: wins(classic[t], network[t]) for t in MARKS}
out["network_better_at_equal_steps"] = {t: wins(network[t], classic[t]) for t in MARKS}
out["network_better_than_any_classic"] = {t: all(wins(network[t], classic[m]) for m in MARKS) for t in MARKS}
out["log_gap"] = {t: float(np.mean(classic[t] - network[t])) for t in MARKS}  # above 0: network leaves less energy

refs = [base.reference(p.scene, FRAME) for p in tune]
kernels = KERNELS + [dict(splat=s, scale=x) for s in (1, 2) for x in (2., 2.8)]


def best(shifts):
    gm = [np.mean([.5 * np.log(e["smape"] * e["nrmse"]) for e in (base.errors(image(p, s, k), r) for p, s, r in zip(tune, shifts, refs))])
          for k in kernels]
    return dict(error=float(np.exp(min(gm))), kernel=kernels[int(np.argmin(gm))])


out["images"].append(dict(arm="still", iterations=0) | best([np.zeros_like(p.home) for p in tune]))
for arm, option in (("classic", out["classic"][30]["option"]), ("nedo", (first["tuning_energy"]["rho"],)), ("no_graph", (first["tuning_energy"]["rho"],))):
    paths = [solve(p, step(arm, option), MARKS) for p in tune]
    for t in MARKS:
        moved = np.mean([np.linalg.norm(r[t][0], axis=1).mean() for r in paths]) * base.P
        out["images"].append(dict(arm=arm, iterations=t, moved_pixels=float(moved), remaining=float(np.exp(np.mean([log(r, t) for r in paths]))))
                             | best([r[t][0] for r in paths]))
(HERE / "results" / "followup.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf8")
print(json.dumps({k: v for k, v in out.items() if k != "images"}, indent=1))
for r in out["images"]:
    print(r)

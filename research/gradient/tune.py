"""Picks multigrid settings on training rooms, so the baseline is as strong as the net."""
import json

import numpy as np

import native
from native import config
from train import KEYS, make

CYCLES = ((0, 1), (0, 2), (1, 1), (2, 2))


def main(count=16, iters=6):
    data = make(96)
    idx = np.linspace(0, 95, count).astype(int)
    probs = [({k: np.ascontiguousarray(data[k][i]) for k in KEYS}, np.ascontiguousarray(data["X"][i])) for i in idx]
    rows = []
    for pre, post in CYCLES:
        for mix, scale in ((1., .5), (0., .5), (0., .6), (0., .7), (0., .8), (0., 1.)):
            c = config(pre=pre, post=post, mix=mix, scale=scale, min_size=300)
            logs, ms = [], []
            for p, x in probs:
                r = native.solve(p, p["P"], iters, c, trace=True)
                base = native.gap(p, p["P"], x)
                logs.append([np.log10(max(native.gap(p, t, x)/base, 1e-12)) for t in r["trail"]])
                ms.append(min(native.solve(p, p["P"], iters, c)["ms"] for _ in range(3)))
            rows.append(dict(pre=pre, post=post, mix=mix, scale=scale, ms=float(np.mean(ms)),
                             log10_gap=np.mean(logs, 0).round(3).tolist()))
            print(f"V({pre},{post}) mix {mix:.1f} scale {scale:.2f} {rows[-1]['ms']:6.2f} ms  gap",
                  *(f"{v:.2f}" for v in rows[-1]["log10_gap"]), flush=True)
    best = {}
    for pre, post in CYCLES:
        best[f"v{pre}{post}"] = min((r for r in rows if (r["pre"], r["post"]) == (pre, post)),
                                    key=lambda r: sum(r["log10_gap"][:4]))
    (native.HERE/"results").mkdir(exist_ok=True)
    (native.HERE/"results"/"tune.json").write_text(json.dumps(dict(best=best, rows=rows), indent=1))
    print({k: (v["mix"], v["scale"]) for k, v in best.items()})


if __name__ == "__main__":
    main()

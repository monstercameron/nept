"""Convergence per iteration from identical starts, ignoring cost. Usage: iterate.py [SEED_OF_WEIGHTS]

Answers whether an optimizer that sees only residuals and history (NeDO's published inputs) can replace
the curvature that a Newton step uses. Runs in torch, so no timing is reported here.
"""
import json
import sys

import numpy as np
import torch

from classical import OUT
from model import HALF, Gradient, Problem, Vertex, clip, newton
from scenes import HERE, SCENES, classify, problems

STEPS = (0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


@torch.no_grad()
def main(seed):
    torch.set_num_threads(3)
    g, s = Gradient(), Vertex(32, False)
    for net, arm in ((g, "grad"), (s, "step")):
        net.load_state_dict(torch.load(HERE / "weights" / f"{arm}_{seed}.pt", weights_only=True))
    g, s, out = g.double(), s.double(), {}
    for name in SCENES:
        p, starts = problems(name, 20, 3, 5000), 32
        i = np.repeat(np.arange(p["n"]), starts)
        t = lambda a: torch.tensor(a[i], dtype=torch.float64)
        q = Problem(name, t(p["s"][p["g"]][:, SCENES[name]["surf"]]), t(p["D"]), t(p["L"]))
        x0 = (2 * torch.rand(len(i), q.k, 2, dtype=torch.float64, generator=torch.Generator().manual_seed(4)) - 1) * HALF
        out[name] = {}
        for arm in ("clipped Newton", "learned step", "NeDO-style, no curvature"):
            x, m, curve = x0.clone(), g.start(x0), []
            m["s"] = m["s"].double()
            for n in range(STEPS[-1] + 1):
                if n in STEPS:
                    c = q.system(x, False)
                    done = (c.norm(dim=-1) < 1e-5).all(-1)
                    code = classify(p, x.reshape(p["n"], starts, -1).numpy(), done.reshape(p["n"], starts).numpy())[0]
                    curve.append(dict(step=n, median=float(c.square().sum((-1, -2)).sqrt().median()), valid=float((code == 0).mean())))
                if arm.startswith("NeDO"):
                    dx, m = g(q.system(x, False), m)
                else:
                    sys_ = q.system(x)
                    dx = clip(newton(*sys_), .35) if arm.startswith("clipped") else s(q, x, sys_)
                x = (x + dx).clamp(-HALF, HALF)
            out[name][arm] = curve
        print(f"\n{name}: median residual (valid %) after n iterations")
        print(" " * 26 + "".join(f"{n:>15d}" for n in STEPS))
        for arm, c in out[name].items():
            print(f"{arm:26s}" + "".join(f"{r['median']:9.1e}{100 * r['valid']:5.0f}%" for r in c), flush=True)
    (OUT / f"iterate_{seed}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 0)

"""Energy-only training with a hard wall-clock limit. Usage: train.py ARM [SECONDS] [SEED]

seed    one learned displacement from 18 local features and an 8-point residual ring, judged after two Newton steps
local   the same without the ring
step    learned step applied up to three times, judged by the energy right after each step
grad    NeDO-style optimizer without curvature, applied up to 16 times, width 64
grad16  the same with width 16, about 14 times fewer multiplications
"""
import json
import sys
import time

import numpy as np
import torch

from model import HALF, Gradient, Problem, Vertex, clip, energy, newton
from scenes import ROOT, SCENES, endpoints, surfaces

ARMS = {"seed": dict(ring=True, look=2, roll=1), "local": dict(ring=False, look=2, roll=1),
        "step": dict(ring=False, look=0, roll=3), "grad": dict(look=0, roll=16), "grad16": dict(look=0, roll=16)}
FLOOR = 1e-7


def walk(p, x, steps, cap=.35):
    for _ in range(steps):
        x = (x + clip(newton(*p.system(x)), cap)).clamp(-HALF, HALF)
    return x


def pool(name, count, seed):
    """Problems plus two starting states: the smooth macro path and a converged path for moving lights."""
    rng = np.random.default_rng(seed)
    s = surfaces(name, count, rng)[:, SCENES[name]["surf"]]
    D, L = endpoints(name, count, rng)
    p = Problem(name, *(torch.tensor(a, dtype=torch.float32) for a in (s, D, L)))
    with torch.no_grad():
        smooth = Problem(name, p.S.clone(), p.D, p.L)
        smooth.S[..., 2] = 0
        t = torch.linspace(0, 1, p.k + 2)[1:-1, None]
        mid = walk(smooth, p.D[:, None, :2] * (1 - t) + p.L[:, None, :2] * t, 8)
        root = walk(p, mid, 12)
        good = energy(p.system(root, False)) < 1e-8
    return p, mid, root, good


def main(arm, seconds, seed):
    a = ARMS[arm]
    torch.manual_seed(seed)
    torch.set_num_threads(3)
    gen, begin = torch.Generator().manual_seed(seed), time.time()
    pools = {n: pool(n, 8192, 7_000_000 + 100 * seed + i) for i, n in enumerate(SCENES)}
    print(f"{arm}: pools ready {time.time() - begin:.1f}s", flush=True)
    net = Gradient(16 if arm == "grad16" else 64) if arm.startswith("grad") else Vertex(32, a["ring"])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    size, n, log, names = 1024, 0, [], list(SCENES)
    start = time.time()
    while (used := time.time() - start) < seconds:
        for g in opt.param_groups:
            g["lr"] = 2e-3 * .5 * (1 + np.cos(np.pi * used / seconds)) + 2e-5
        P, mid, root, good = pools[names[n % len(names)]]
        i = torch.randint(len(mid), (size,), generator=gen)
        p, r = P.take(i), torch.rand(size, generator=gen)
        jitter = .35 * torch.rand(size, 1, 1, generator=gen) * torch.randn(size, p.k, 2, generator=gen)
        x = torch.where(r[:, None, None] < .4, (2 * torch.rand(size, p.k, 2, generator=gen) - 1) * HALF, mid[i] + jitter)
        moved = (r > .75) & good[i]  # a previously converged path after the light has moved
        x = torch.where(moved[:, None, None], root[i], x).clamp(-HALF, HALF)
        p.L = p.L + moved[:, None] * .15 * torch.randn(size, 3, generator=gen)
        roll = int(torch.randint(a["roll"], (1,), generator=gen))
        if arm.startswith("grad"):
            m = net.start(x)
            with torch.no_grad():
                for _ in range(roll):
                    dx, m = net(p.system(x, False), m)
                    x = (x + dx).clamp(-HALF, HALF)
            dx, _ = net(p.system(x, False), m)
        else:
            with torch.no_grad():
                for _ in range(roll):
                    x = (x + net(p, x)).clamp(-HALF, HALF)
            dx = net(p, x)
        y = (x + dx).clamp(-HALF, HALF)
        y = walk(p, y, a["look"])
        loss = (energy(p.system(y, False)) + FLOOR).log().mean()
        opt.zero_grad()
        loss.backward()
        norm = nn_clip(net)
        if np.isfinite(norm):
            opt.step()
        if n % 200 < len(names):
            log.append((n, names[n % len(names)], loss.item()))
        n += 1
    out = ROOT / "research" / "manifold" / "weights"
    out.mkdir(exist_ok=True)
    torch.save(net.state_dict(), out / f"{arm}_{seed}.pt")
    last = {s: [round(l, 2) for _, q, l in log if q == s][:: max(1, len(log) // 64)] for s in names}
    info = dict(arm=arm, seed=seed, steps=n, seconds=used, batch=size, parameters=sum(q.numel() for q in net.parameters()), loss=last)
    (out / f"{arm}_{seed}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def nn_clip(net):
    return float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.))


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 60, int(sys.argv[3]) if len(sys.argv) > 3 else 0)

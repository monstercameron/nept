"""Trains the smoother on the reconstruction energy of random rooms.

The loss is the log energy gap after each guarded step. The gap needs the
minimum energy of the same noisy problem, obtained from a converged multigrid
solve. No reference image is loaded anywhere in this file.
"""
import argparse
import json
import time

import numpy as np
import torch

import native
from data import capture
from model import Smoother, Solver
from scenes import room

KEYS = ("P", "Gx", "Gy", "a", "wx", "wy")


def make(count, size=128, first=0):
    path = native.WORK/f"train_{first}_{count}_{size}.npz"
    if path.exists():
        return dict(np.load(path))
    rows = []
    for i in range(first, first+count):
        spp = (2, 4, 8, 16)[i % 4]
        p, _ = capture(room(i), size, size, spp, 7000+i, weighting="fixed" if i % 8 == 7 else "variance")
        p["X"] = native.minimizer(p)
        rows.append(p)
    out = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.savez(path, **out)
    return out


def tensors(data, idx, flip=0):
    """Batch of problems. Mirrored copies need their edges shifted and gradients negated."""
    d = {k: torch.from_numpy(data[k][idx]) for k in (*KEYS, "X")}
    d = {k: v.movedim(-1, 1) if v.ndim == 4 else v[:, None] for k, v in d.items()}
    if flip & 1:
        d = {k: v.flip(-1) for k, v in d.items()}
        d["Gx"], d["wx"] = -d["Gx"].roll(-1, -1), d["wx"].roll(-1, -1)
    if flip & 2:
        d = {k: v.flip(-2) for k, v in d.items()}
        d["Gy"], d["wy"] = -d["Gy"].roll(-1, -2), d["wy"].roll(-1, -2)
    if flip & 4:
        d = {k: v.transpose(-1, -2) for k, v in d.items()}
        d["Gx"], d["Gy"], d["wx"], d["wy"] = d["Gy"], d["Gx"], d["wy"], d["wx"]
    return d


def rollout(d, net, steps, pre, mix, scale, train=True, loss="energy", min_size=300, coarse=12):
    """Log10 energy gap relative to the noisy primal after each step."""
    s = Solver(d["a"], d["wx"], d["wy"], min_size, coarse, mix, scale, pre)
    x, state, gaps = d["P"], None, []
    g = s.apply(x-d["X"])
    energy = lambda e: .5*(e*s.apply(e)).sum((1, 2, 3))
    distance = lambda e: e.square().sum((1, 2, 3))
    measure = energy if loss == "energy" else distance
    start, last = energy(x-d["X"]), measure(x-d["X"])
    for _ in range(steps):
        x, g, state = s.step(x, g, net, state)
        now = measure(x-d["X"])
        if train:
            (now/last).clamp_min(1e-9).log().mean().div(steps).backward()
        x, g, state, last = x.detach(), g.detach(), tuple(v.detach() for v in state), now.detach()
        gaps.append((energy(x-d["X"])/start).clamp_min(1e-12).log10())
    return torch.stack(gaps, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="net")
    ap.add_argument("--constant", action="store_true")
    ap.add_argument("--loss", choices=("energy", "distance"), default="energy",
                    help="distance: to the converged solution of the same noisy problem, not a reference")
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--rooms", type=int, default=96)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--min-size", type=int, default=300, help="huge value: one level, no multigrid")
    ap.add_argument("--pre", type=int, default=0)
    ap.add_argument("--mix", type=float, default=0.)
    ap.add_argument("--scale", type=float, default=.7)
    ap.add_argument("--minutes", type=float, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(1)
    data, val = make(a.rooms), make(16, first=900)
    net = Smoother(a.constant, not a.no_history).to(a.device)
    place = lambda d: {k: v.contiguous().to(a.device) for k, v in d.items()}
    opt = torch.optim.Adam(net.parameters(), a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.updates, a.lr/30)
    rng, start, log = np.random.default_rng(1), time.time(), []
    for i in range(a.updates):
        opt.zero_grad()
        d = place(tensors(data, rng.integers(0, a.rooms, a.batch), int(rng.integers(8))))
        g = rollout(d, net, a.steps, a.pre, a.mix, a.scale, loss=a.loss, min_size=a.min_size)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        sched.step()
        if i % 50 == 0 or i+1 == a.updates:
            with torch.no_grad():
                v = rollout(place(tensors(val, np.arange(16))), net, max(5, a.steps), a.pre, a.mix, a.scale, train=False, min_size=a.min_size).mean(0)
            log.append(dict(update=i, seconds=time.time()-start, val_log10_gap=v.tolist()))
            print(f"{a.name} {i:5d} {time.time()-start:6.0f}s  gap", *(f"{t:.2f}" for t in v[:12]), flush=True)
        if time.time()-start > a.minutes*60:
            print("time limit reached at update", i)
            break
    out = native.HERE/"weights"
    out.mkdir(exist_ok=True)
    np.save(out/f"{a.name}.npy", net.export())
    (out/f"{a.name}.json").write_text(json.dumps(dict(args=vars(a), log=log), indent=1))


if __name__ == "__main__":
    main()

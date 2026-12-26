"""Moving-lamp frames: table solver against the patch-solver baselines.

Same ray list, converged reference, first frame, lamp path, tone mapping and
image copy for every method, all taken from the patch-solver study. Quality
frames and timed blocks are separate, as in its bench.py and sustained.py.
"""
import argparse
import copy
import json

import numpy as np
import torch

import deps
import scenes as sc
from bench import Player, positions
from heldout import Case
from runtime import Runtime
from sustained import stats, tick
from wavelet import Solver, Tables

try:
    from doorway import Doorway
except ImportError:
    Doorway = None

PT_FRAMES = (12, 24, 25, 49)
ROOM_FRAMES = (24, 25, 48, 49)                       # 24 and 48 only feed the frame-to-frame error
# name: (basis, options)
ARMS = {
    "linear_0": ("linear", {}),
    "linear_32": ("linear", dict(every=32)),
    "linear_16": ("linear", dict(every=16)),
    "linear_8": ("linear", dict(every=8)),
    "linear_8c": ("linear", dict(every=8, whole=True)),
    "linear_4": ("linear", dict(every=4)),
    "linear_8g": ("linear", dict(every=8, gate=True)),
    "linear_4g": ("linear", dict(every=4, gate=True)),
    "linear_2g": ("linear", dict(every=2, gate=True)),
    "linear_2": ("linear", dict(every=2)),
    "linear_1": ("linear", dict(every=1)),
    "mean_0": ("mean", {}),
    "mean_8": ("mean", dict(every=8)),
    "mean_1": ("mean", dict(every=1)),
    "haar_0": ("haar", {}),
    "quadratic_0": ("quadratic", {}),
    "quadratic_16": ("quadratic", dict(every=16)),
    "quadratic_2g": ("quadratic", dict(every=2, gate=True)),
    "quadratic_4g": ("quadratic", dict(every=4, gate=True)),
    "quadratic_4": ("quadratic", dict(every=4)),
    "linear_n16": ("linear", dict(keep=16)),
    "linear_n64": ("linear", dict(keep=64)),
    "linear_n16r": ("linear", dict(keep=16, again=True)),
    "linear_n64r": ("linear", dict(keep=64, again=True)),
    "linear_n256r": ("linear", dict(keep=256, again=True)),
    "linear_n16r_16g": ("linear", dict(keep=16, again=True, every=16, gate=True)),
    "linear_n16r_8g": ("linear", dict(keep=16, again=True, every=8, gate=True)),
    "linear_n16r_4g": ("linear", dict(keep=16, again=True, every=4, gate=True)),
    "linear_n64r_8g": ("linear", dict(keep=64, again=True, every=8, gate=True)),
    "linear_n64r_4g": ("linear", dict(keep=64, again=True, every=4, gate=True)),
    "mean_n64r": ("mean", dict(keep=64, again=True)),
    "quadratic_n64r": ("quadratic", dict(keep=64, again=True)),
    "linear_mc8": ("linear", dict(sample=8)),
    "linear_mc4": ("linear", dict(sample=4)),
    "linear_nodirect": ("linear", dict(direct="tables")),
}
BASE = ("cells_1", "cells_2", "twolevelb_2", "exact3b_4", "nept_2")


class WavePlayer:
    """Same captured frame as bench.Player: lamp update, light, tone mapping."""
    def __init__(self, case, solver, view):
        self.solver, self.pos = solver, torch.zeros((), device="cuda")
        self.last = torch.zeros_like(case.rho)
        self.older = self.last                       # no lamp or lighting extrapolation

        def forward():
            e = case.lamp(self.pos).contiguous()
            y = solver.frame(e)
            self.last.copy_(y)
            rgb = (y+e)[0, view]
            return ((rgb/(1+rgb))**(1/2.2)*255).round().byte()
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            forward()
            forward()
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.image = forward()

    def reset(self, x):
        self.last.copy_(x)
        self.solver.reset(x)


def load_pt(layout, seed, speed, frame):
    path = sc.HERE/"cache"/f"pt_{layout}_{seed}_{speed}_{frame}.pt"
    if not path.exists():
        return None                                  # never written from here
    image, linear = torch.load(path, weights_only=True)
    return image.numpy().astype(float), linear.cuda()


def other_rays(case, x_frames, path):
    """Image difference between two converged solutions that differ in ray list only."""
    scene = copy.copy(case.scene)
    scene.seed = case.scene.seed+999983
    twin = copy.copy(case)
    twin.hits = sc.ray_list(scene, case.factor)
    twin.probs = dict(case.probs)
    out = {}
    for i, ref in x_frames.items():
        e, x = case.lamp(path[i]), ref
        for _ in range(200):
            y = twin.rho*twin.transport(e+x)
            done = (y-x).abs().max() < 1e-5
            x = y
            if done:
                break
        out[i] = case.error(x, ref)
    return out


@torch.no_grad()
def quality(case, players, path, layout, seed, speed):
    refs, x = [], None
    for at in path:
        x = case.converge(case.lamp(at), x)
        refs.append(x.cpu())
    first, view, rows = refs[0].cuda(), case.view.long(), {}
    for name, p in players.items():
        p.reset(first)
        rows[name] = []
        rooms = Doorway(case) if Doorway and layout == "doorway" else None
        for i, at in enumerate(path):
            if i == 0:
                continue
            if i == 49:                              # the baselines are told about the jump
                p.older.copy_(p.last)
            tick(p, at)
            image, y, ref = p.image.cpu().numpy(), p.last, refs[i].cuda()
            row = dict(frame=i, image_error=case.error(y, ref), patch_error=100*((y-ref).norm()/ref.norm()).item())
            pt = load_pt(layout, seed, speed, i) if i in PT_FRAMES else None
            if pt:
                e = case.lamp(at)
                lit = e[0, view][..., 0] == 0
                def against(img, linear):
                    d = linear[lit]-pt[1][lit]
                    return [100*(d.norm()/pt[1][lit].norm()).item(), float(np.abs(img-pt[0]).mean())]
                row["pt"], row["floor"] = against(image, (y+e)[0, view]), against(sc.res.display((ref+e)[0, view]), (ref+e)[0, view])
            if rooms and i in ROOM_FRAMES:
                row["rooms"] = rooms.measure(i, y, ref, pt[1] if pt else None)
            rows[name].append(row)
    out = {}
    for name, v in rows.items():
        err = [r["image_error"] for r in v]
        out[name] = dict(mean=sum(err[:48])/48, max=max(err[:48]), reversal=err[24], jump=err[48], after=err[49:],
                         patch_mean=sum(r["patch_error"] for r in v[:48])/48, patch_jump=v[48]["patch_error"],
                         pt={r["frame"]: dict(error=r["pt"][0], levels=r["pt"][1], floor=r["floor"][0], floor_levels=r["floor"][1]) for r in v if "pt" in r},
                         rooms={r["frame"]: r["rooms"] for r in v if r["frame"] in (25, 49) and "rooms" in r},
                         per_frame=err)
    return out, {i: refs[i].cuda() for i in PT_FRAMES}


@torch.no_grad()
def sustained(players, first, path, block, blocks):
    """The loop of the patch-solver sustained test: blocks of unscored consecutive frames."""
    times, gpu, loop = {k: [] for k in players}, {k: [] for k in players}, path[1:49]
    for b in range(blocks+1):
        order = list(players.items())
        order = order[b % len(order):]+order[:b % len(order)]
        for k, p in (order if b % 2 else order[::-1]):
            p.reset(first)
            t = [tick(p, loop[i % len(loop)]) for i in range(block)]
            if b:
                times[k] += t[8:]
            # Device time of the graph alone, a few frames per block.
            for i in range(8):
                a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                p.pos.fill_(loop[i])
                a.record()
                p.graph.replay()
                z.record()
                z.synchronize()
                if b:
                    gpu[k].append(a.elapsed_time(z))
    return {k: dict(stats(t), gpu=stats(gpu[k])) for k, t in times.items()}


def show(q, t):
    print(f"{'method':16s} {'mean%':>8s} {'max%':>8s} {'rev25%':>8s} {'jump%':>8s} {'after%':>8s} | {'frame ms':>8s} {'p95':>7s} {'gpu ms':>7s} | PT % (floor) @12 24 25 49")
    for k in q or t:
        r, ms = q.get(k), t.get(k)
        if not r:
            print(f"{k:16s} {'':44s} | {ms['median']:8.2f} {ms['p95']:7.2f} {ms['gpu']['median']:7.2f}", flush=True)
            continue
        pts = " ".join(f"{p['error']:.2f}({p['floor']:.2f})" for p in r["pt"].values())
        clock = f"{ms['median']:8.2f} {ms['p95']:7.2f} {ms['gpu']['median']:7.2f}" if ms else " "*24
        print(f"{k:16s} {r['mean']:8.4f} {r['max']:8.4f} {r['reversal']:8.4f} {r['jump']:8.4f} {r['after'][0]:8.4f} | {clock} | {pts}", flush=True)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", default="doorway", choices=sc.TEST_LAYOUTS)
    parser.add_argument("--seed", type=int, default=10138)
    parser.add_argument("--grid", type=int, default=72)
    parser.add_argument("--speed", type=float, default=2.)
    parser.add_argument("--block", type=int, default=56)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--arms", nargs="+", default=list(ARMS))
    parser.add_argument("--base", nargs="+", default=list(BASE))
    parser.add_argument("--part", default="both", choices=("quality", "time", "both"))
    parser.add_argument("--twin", action="store_true", help="also solve an independent ray list")
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    sc.res.initialize()
    case = Case(args.layout, args.seed, args.grid//9, coarse=("parent",))
    run = Runtime(case, nets=())
    run.sort_rays()
    view = case.view.long()
    path = positions(round(case.scene.scene[2, 2].item()*9), args.speed)
    players = {k: Player(run, k, "predict", view) for k in args.base}
    tables = {}
    for name in args.arms:
        base, options = ARMS[name]
        if base not in tables:
            tables[base] = Tables(case, base, run.hits)
        players[name] = WavePlayer(case, Solver(tables[base], **options), view)
    q, t = {}, {}
    if args.part != "time":
        q, kept = quality(case, players, path, args.layout, args.seed, args.speed)
    if args.part != "quality":
        t = sustained(players, case.converge(case.lamp(path[0])), path, args.block, args.blocks)
    result = dict(vars(args), patch_solver=deps.commit(), patches=run.n, cells=run.cells, quality=q, sustained=t,
                  tables={k: dict(ms=v.ms, megabytes=v.memory(), filled=v.filled) for k, v in tables.items()})
    print(f"\n{args.layout} seed {args.seed} grid {args.grid} patches {run.n}")
    show(q, t)
    if args.twin and q:
        result["other_ray_list"] = other_rays(case, kept, path)
        print("converged solution of an independent ray list, image error %", result["other_ray_list"])
    print(json.dumps(result["tables"]))
    deps.RESULTS.mkdir(exist_ok=True)
    (deps.RESULTS/f"{args.part}{args.tag}_{args.layout}_{args.seed}_{args.grid}.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()

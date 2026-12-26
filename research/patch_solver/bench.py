"""Moving-lamp frames in the project's rooms: true error and GPU time per method.

Every method gets the same ray list, the same converged frame 0, the same guess
rule and the same display path. Methods alternate order every frame. Scoring
runs between timed frames and never feeds back into a solver.
"""
import argparse
import json
from statistics import median
from time import perf_counter

import numpy as np
import torch

import scenes as sc
from heldout import Case
from runtime import GATHERS, METHODS, Runtime
from solver import iterate
from temporal import predict

DEFAULT = ("nept_1", "nept_2", "nept_4", "exact3_2", "exact3_3", "exact3_4", "exact3b_2", "exact3b_3", "exact3b_4",
           "exact3b_6", "netb_2", "netb_3", "netb_4", "linearb_3", "net_coarseb_2", "twolevelb_2", "twolevelb_3",
           "cells_1", "cells_2", "cellmean4_1", "cellnet2_1", "bounce_1")
PT_FRAMES = (12, 24, 25, 49)


def positions(cell, speed):
    """temporal.py's path: out and back, then a jump. The test never announces speed."""
    sign = 1 if cell >= 3 else -1
    room = 16*(cell if sign > 0 else 6-cell)
    path = [sign*min(min(i, 48-i)*speed, room) for i in range(49)]
    jump = min(64., room)
    return path+[sign*(jump-k*speed) for k in range(4)]


class Player:
    """One method as a captured graph with its own history."""
    def __init__(self, run, name, mode, view, sort=True):
        self.name, case = name, run.case
        self.pos = torch.zeros((), device="cuda")
        self.last, self.older = (torch.zeros_like(case.rho) for _ in range(2))

        def forward():
            e = case.lamp(self.pos).contiguous()
            x0 = predict(self.last, self.older, mode).contiguous()
            if name.startswith("nept"):
                def gather(x):
                    y = torch.empty_like(x)
                    run.trace((e+x).contiguous(), y)
                    return y
                for y in iterate(gather, case.rho, torch.zeros_like(x0), sc.res.model, int(name[5:]), initial=x0):
                    pass
            else:
                y = run.frame(e, x0, METHODS[name])
            self.older.copy_(self.last)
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

    def reset(self, x, older=None):
        self.last.copy_(x)
        self.older.copy_(x if older is None else older)

    def frame(self, at):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        start = perf_counter()
        self.pos.fill_(at)
        a.record()
        self.graph.replay()
        b.record()
        image = self.image.cpu().numpy()
        wall = 1000*(perf_counter()-start)
        return image, a.elapsed_time(b), wall


def path_traced(case, seed, layout, at, i, speed):
    """8,192 paths per pixel with the lamp moved, disjoint from every solver ray."""
    path = sc.HERE/"cache"/f"pt_{layout}_{seed}_{speed}_{i}.pt"
    if not path.exists():
        s = case.scene
        keep = s.scene[2, 2].clone()
        s.scene[2, 2] = keep-at/144
        image, linear, _ = s.classic(8192, 4096)
        s.scene[2, 2] = keep
        path.parent.mkdir(exist_ok=True)
        torch.save((torch.from_numpy(image), linear.cpu()), path)
    image, linear = torch.load(path, weights_only=True)
    return image.numpy().astype(float), linear.cuda()


@torch.no_grad()
def bench(layout, seed, grid, mode, speed, names, cycles, sort, pt):
    case = Case(layout, seed, grid//9, coarse=("parent",))
    run = Runtime(case)
    if sort:
        run.sort_rays()
    view = case.view.long()
    path = positions(round(case.scene.scene[2, 2].item()*9), speed)
    refs, x = [], None
    for at in path:
        x = case.converge(case.lamp(at), x)
        refs.append(x.cpu())
    players = {k: Player(run, k, mode, view) for k in names if not (k.startswith(("long", "wide")) and "net_"+k[:4] not in run.weights)}
    rows = {k: [] for k in players}
    first = refs[0].cuda()
    for p in players.values():                       # warm-up, discarded
        p.reset(first)
        for _ in range(4):
            p.frame(path[0])
    for cycle in range(cycles):
        for p in players.values():
            p.reset(first)
        for i, at in enumerate(path):
            if i == 0:
                continue
            e, ref = case.lamp(at).contiguous(), refs[i].cuda()
            scale = ref.norm()
            check = cycle == 0 and pt and i in PT_FRAMES
            if check:
                pt_image, pt_linear = path_traced(case, seed, layout, at, i, speed)
                lit = e[0, view][..., 0] == 0
                def against(img, linear):
                    d = linear[lit]-pt_linear[lit]
                    return dict(pt_linear=100*(d.norm()/pt_linear[lit].norm()).item(), pt_levels=float(np.abs(img-pt_image).mean()))
                floor = against(sc.res.display((ref+e)[0, view]), (ref+e)[0, view])
            order = list(players.values())
            order = order[i % len(order):]+order[:i % len(order)]
            for p in (order if i % 2 else order[::-1]):
                if i == 49:                          # announced jump: no extrapolation
                    p.older.copy_(p.last)
                image, gpu, wall = p.frame(at)
                row = dict(cycle=cycle, frame=i, gpu_ms=gpu, frame_ms=wall)
                if cycle == 0:
                    y = p.last
                    row.update(image_error=case.error(y, ref), patch_error=100*((y-ref).norm()/scale).item(),
                               finite=bool(y.isfinite().all()))
                    if check:
                        row.update(against(image, (y+e)[0, view]), floor=floor)
                rows[p.name].append(row)
    out = []
    for k, v in rows.items():
        q = [r for r in v if r["cycle"] == 0]
        err = [r["image_error"] for r in q if r["frame"] < 49]
        t = sorted(r["gpu_ms"] for r in v)
        w = sorted(r["frame_ms"] for r in v)
        at95 = lambda a: a[min(len(a)-1, int(.95*len(a)))]
        pts = [r for r in q if "pt_linear" in r]
        out.append(dict(method=k, full_gathers=int(k[5:]) if k.startswith("nept") else GATHERS[k],
            motion_mean_error=sum(err)/len(err), motion_max_error=max(err),
            jump_error=next(r["image_error"] for r in q if r["frame"] == 49),
            gpu_median_ms=median(t), gpu_p95_ms=at95(t), frame_median_ms=median(w), frame_p95_ms=at95(w),
            samples=len(t), pt=[{a: r[a] for a in ("frame", "pt_linear", "pt_levels", "floor")} for r in pts]))
    return dict(layout=layout, seed=seed, grid=grid, patches=run.n, spp=run.spp, start=mode, speed=speed,
                sorted_rays=sort, cycles=cycles, summary=out, frames=rows)


def show(result):
    print(f"\n{result['layout']} seed {result['seed']} grid {result['grid']} start={result['start']} "
          f"speed={result['speed']} sorted={result['sorted_rays']} patches={result['patches']}")
    print(f"{'method':14s} gath  mean%    max%    jump%    gpu med   p95 | frame med   p95 |  PT linear% @frame (floor)")
    for r in result["summary"]:
        pts = " ".join(f"{p['pt_linear']:.2f}({p['floor']['pt_linear']:.2f})" for p in r["pt"])
        print(f"{r['method']:14s} {r['full_gathers']:3d} {r['motion_mean_error']:8.4f} {r['motion_max_error']:8.4f} {r['jump_error']:8.4f} "
              f"{r['gpu_median_ms']:8.2f} {r['gpu_p95_ms']:7.2f} | {r['frame_median_ms']:7.2f} {r['frame_p95_ms']:7.2f} | {pts}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=sc.TEST_LAYOUTS, default="doorway")
    parser.add_argument("--seed", type=int, default=10138)
    parser.add_argument("--grid", type=int, default=72)
    parser.add_argument("--start", choices=("reuse", "predict"), default="predict")
    parser.add_argument("--speed", type=float, default=.5)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--unsorted", action="store_true")
    parser.add_argument("--pt", action="store_true")
    parser.add_argument("--methods", nargs="+", default=DEFAULT)
    parser.add_argument("--tag", default="")
    parser.add_argument("--out", help="result file name, for runs scored for quality only")
    args = parser.parse_args()
    sc.res.initialize()
    result = bench(args.layout, args.seed, args.grid, args.start, args.speed, args.methods, args.cycles,
                   not args.unsorted, args.pt)
    show(result)
    name = f"bench{args.tag}_{args.layout}_{args.seed}_{args.grid}_{args.start}_{args.speed:g}{'_unsorted' if args.unsorted else ''}.json"
    (sc.HERE/"results").mkdir(exist_ok=True)
    (sc.HERE/"results"/(args.out or name)).write_text(json.dumps(result, indent=1))

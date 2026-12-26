"""Definitive timing: back-to-back frames, and full cold rebuilds.

Sustained: each method runs blocks of consecutive moving-lamp frames with no
scoring in between. A frame includes the lamp update, solve, tone mapping and
the copy of the finished image to the CPU. Blocks rotate between methods.
Cold: surfaces changed and no history. The clock covers the ray list and every
table the method needs, then one frame from black.
"""
import argparse
import json
from statistics import median
from time import perf_counter

import torch

import scenes as sc
from bench import Player, positions
from heldout import Case
from runtime import GATHERS, METHODS, Runtime

ARMS = ("nept_2", "exact3b_3", "exact3b_4", "exact3b_5", "exact3b_6", "netb_3", "netb_4", "wideb_4", "twolevelb_2",
        "cells_1", "cells_2", "cellss_2", "cellmean4_1")
COLD = ("exact3b_4", "exact3b_6", "exact3b_8", "netb_4", "twolevelb_2", "cells_1", "cells_2", "cellmean4_1", "cellmean6_1")


def stats(t):
    t = sorted(t)
    return dict(median=median(t), p95=t[min(len(t)-1, int(.95*len(t)))], mean=sum(t)/len(t), samples=len(t))


def tick(p, at):
    start = perf_counter()
    p.pos.fill_(at)
    p.graph.replay()
    p.image.cpu()
    return 1000*(perf_counter()-start)


@torch.no_grad()
def sustained(run, view, path, block, blocks, arms):
    case = run.case
    first = case.converge(case.lamp(path[0]))
    players = {k: Player(run, k, "predict", view) for k in arms}
    times = {k: [] for k in arms}
    loop = path[1:49]
    for b in range(blocks+1):                       # block 0 is warm-up
        order = list(players.items())
        order = order[b % len(order):]+order[:b % len(order)]
        for k, p in (order if b % 2 else order[::-1]):
            p.reset(first)
            t = [tick(p, loop[i % len(loop)]) for i in range(block)]
            if b:
                times[k] += t[8:]                   # settle after switching method
    return {k: dict(stats(t), full_gathers=int(k[5:]) if k.startswith("nept") else GATHERS[k],
                    fps_from_mean=1000*len(t)/sum(t)) for k, t in times.items()}


@torch.no_grad()
def cold(run, view, path, repeats, arms):
    """Everything after a surface change, in one timed sequence."""
    case, out = run.case, {}
    e = case.lamp(path[0]).contiguous()
    ref, zero = case.converge(e), torch.zeros_like(case.rho)
    keep = run.hits
    times = {k: [] for k in arms}
    parts = {k: [] for k in arms}
    for i in range(repeats+1):
        for k in (arms if i % 2 else arms[::-1]):
            torch.cuda.synchronize()
            start = perf_counter()
            case.hits = run.hits = sc.ray_list(case.scene, case.factor)
            torch.cuda.synchronize()
            rays = perf_counter()
            if k.startswith("cells") or k.startswith("twolevel"):
                run.build_table()
                run.build_inverse()
            elif k.startswith("cell"):
                run.build_table()
            run.build_shape()
            torch.cuda.synchronize()
            ready = perf_counter()
            y = run.frame(e, zero, METHODS[k])
            sc.res.display((y+e)[0, view])
            end = perf_counter()
            if i:
                times[k].append(1000*(end-start))
                parts[k].append([1000*(rays-start), 1000*(ready-rays), 1000*(end-ready)])
            else:
                out[k] = dict(image_error=case.error(y, ref))
    for k in arms:
        out[k].update(total_ms=stats(times[k]), full_gathers=GATHERS[k],
                      parts_ms=dict(zip(("ray_list", "tables", "solve_and_display"), (median(c) for c in zip(*parts[k])))))
    run.hits = keep
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", default="doorway", choices=sc.TEST_LAYOUTS)
    parser.add_argument("--seed", type=int, default=10138)
    parser.add_argument("--grid", type=int, default=72)
    parser.add_argument("--block", type=int, default=56)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--arms", nargs="+", default=ARMS)
    parser.add_argument("--cold-arms", nargs="+", default=COLD)
    parser.add_argument("--cold", type=int, default=8)
    args = parser.parse_args()
    sc.res.initialize()
    case = Case(args.layout, args.seed, args.grid//9, coarse=("parent",))
    run = Runtime(case)
    run.sort_rays()
    view = case.view.long()
    path = positions(round(case.scene.scene[2, 2].item()*9), 2.)
    warm = sustained(run, view, path, args.block, args.blocks, args.arms)
    print(f"\nSUSTAINED {args.layout} seed {args.seed} grid {args.grid}\n{'method':12s} gath  median    p95    mean   fps")
    for k, v in warm.items():
        print(f"{k:12s} {v['full_gathers']:3d} {v['median']:8.2f} {v['p95']:7.2f} {v['mean']:7.2f} {v['fps_from_mean']:6.1f}")
    result = dict(vars(args), patches=run.n, sustained=warm)
    if args.cold:
        result["cold"] = c = cold(run, view, path, args.cold, list(args.cold_arms))
        print(f"COLD rebuild (unsorted rays)\n{'method':12s} gath  error%  total med    p95 | rays  tables  solve")
        for k, v in c.items():
            print(f"{k:12s} {v['full_gathers']:3d} {v['image_error']:8.3f} {v['total_ms']['median']:8.1f} {v['total_ms']['p95']:7.1f} | "
                  +" ".join(f"{x:7.1f}" for x in v["parts_ms"].values()))
    (sc.HERE/"results"/f"sustained_{args.layout}_{args.seed}_{args.grid}.json").write_text(json.dumps(result, indent=1))

"""Does the shown, clamped image ever score worse than the frame's start?

One extra gather per method and frame, for scoring only, measures the true
residual of exactly what is displayed. Runs the CUDA solver eagerly.
"""
import argparse
import json

import torch

import scenes as sc
from bench import positions
from core import phi
from heldout import Case
from runtime import METHODS, Runtime
from solver import iterate
from temporal import predict

ARMS = ("nept_2", "exact3_3", "exact3b_4", "netb_3", "longb_3", "wideb_3", "twolevelb_2", "cells_1", "cells_2", "cellmean4_1",
        "exact3s_4", "nets_3", "nets_4", "cellss_1", "cellss_2")


@torch.no_grad()
def run(layout, seed, grid, speed):
    case = Case(layout, seed, grid//9, coarse=("parent",))
    r = Runtime(case)
    path = positions(round(case.scene.scene[2, 2].item()*9), speed)
    weight = case.probs[None].weight
    def objective(x, e):
        return phi(case.residual(x.contiguous(), e), weight).flatten()
    refs, x = [], None
    for at in path:
        x = case.converge(case.lamp(at), x)
        refs.append(x)
    out = []
    for name in ARMS:
        if name.startswith(("long", "wide")) and "net_"+name[:4] not in r.weights:
            continue
        last = older = refs[0]
        worse = channels = rejected = error_up = capped = 0
        ratio, clamped, tracked, errors = 0., 0., 0., []
        for i, at in enumerate(path[1:], 1):
            e = case.lamp(at).contiguous()
            if i == 49:
                older = last
            x0 = predict(last, older, "predict").contiguous()
            before = objective(x0, e)
            if name.startswith("nept"):
                zero = torch.zeros_like(x0)
                y = list(iterate(lambda v: case.transport(e+v), case.rho, zero, sc.res.model, int(name[5:]), initial=x0))[-1]
            else:
                y = r.frame(e, x0, METHODS[name]).clone()
                raw, res = r.b.x, r.b.r
                clamped = max(clamped, ((raw < 0)*raw).abs().max().item())
                rejected += int(r.b.reject.sum())
                capped += int((r.b.share < 1).sum())
                # Residual tracked without tracing versus a fresh gather.
                true = case.residual(raw.contiguous(), e)
                tracked = max(tracked, ((true-res).norm()/case.residual(x0, e).norm()).item())
            after = objective(y, e)
            # Ignore channels already at float precision of the lighting itself.
            live = before > 1e-10*(weight*refs[i].square()).sum((0, 1))
            worse += int(((after > before) & live).sum())
            channels += int(live.sum())
            ratio = max(ratio, ((after/before)[live]).max().item()**.5 if live.any() else 0)
            a, b = case.error(y, refs[i]), case.error(x0, refs[i])
            error_up += a > max(b, 1e-3)
            errors.append(a)
            older, last = last, y
        out.append(dict(method=name, frames=len(path)-1, channels=channels, shown_worse_than_start=worse,
            worst_shown_over_start=ratio, frames_with_higher_image_error=error_up, last_round_rejections=rejected, last_round_steps_capped=capped,
            largest_negative_clamped=clamped, tracked_vs_traced=tracked,
            mean_error=sum(errors[:48])/48, max_error=max(errors[:48]), jump_error=errors[48]))
        q = out[-1]
        print(f"{layout:8s} {seed} {grid} {name:12s} worse {worse:3d}/{channels} worst x{ratio:9.4f} err-up {error_up:2d} "
              f"rej {rejected} cap {capped:3d} neg {clamped:.1e} track {tracked:.1e} | mean {q['mean_error']:.4f} max {q['max_error']:.4f} jump {q['jump_error']:.3f}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=sc.TEST_LAYOUTS, required=True)
    parser.add_argument("--seed", type=int, default=10138)
    parser.add_argument("--grid", type=int, default=36)
    parser.add_argument("--speed", type=float, default=2.)
    args = parser.parse_args()
    sc.res.initialize()
    rows = run(args.layout, args.seed, args.grid, args.speed)
    (sc.HERE/"results"/f"guarantee_{args.layout}_{args.seed}_{args.grid}.json").write_text(json.dumps(rows, indent=1))

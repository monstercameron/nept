"""What is left after the tables, and what every stage costs.

1. Error of the all-bounce solution when detail transport is dropped, one-sided
   (F P M, one table) and two-sided (all but Q F Q, needs the second table M F).
2. Is F Q x compressible? Share recovered by the k strongest patch links per row.
3. Is it light or sampling noise? Correlation with an independent ray list.
4. Device time of each stage, table build time and memory, cold rebuild.
"""
import argparse
import copy
import json

import torch

import deps
import scenes as sc
from bench import positions
from heldout import Case
from runtime import METHODS, Runtime
from wavelet import Solver, Tables, clock


def smooth(t, x):
    c = torch.einsum("kq,cqr->ckr", t.dual, x[0].view(t.cells, t.f2, 3))
    return torch.einsum("kq,ckr->cqr", t.phi.float(), c).flatten(0, 1)[None].contiguous()


def dropped(case, t, e, ref, two_sided):
    """Fixed point without F Q, or without Q F Q. Uses full gathers, analysis only."""
    direct, x = case.transport(e), ref.clone()
    for _ in range(150):
        s = smooth(t, x)
        y = case.transport(s)
        if two_sided:
            y = y+smooth(t, case.transport((x-s).contiguous()))
        y = case.rho*(direct+y)
        done = (y-x).abs().max() < 1e-6
        x = y
        if done:
            break
    return case.error(x, ref)


def strongest(hits, field, truth, ks, rows):
    """Relative error of sum_j F_ij q_j over sampled rows when only the k largest counts stay."""
    n, out = len(field), {k: [] for k in ks}
    for part in rows.split(256):
        count = torch.zeros(len(part), n+1, device="cuda")
        h = hits[part].long()+1
        count.scatter_add_(1, h, torch.ones_like(h, dtype=torch.float))
        count = count[:, 1:]
        total = count.sum(1, keepdim=True)
        for k in ks:
            v, j = count.topk(k, 1)
            out[k].append(torch.einsum("ij,ijc->ic", v/total, field[j]))
    return {k: ((torch.cat(v)-truth[rows]).norm()/truth[rows].norm()).item() for k, v in out.items()}


def gpu(fn, n=25):
    t = []
    for _ in range(n):
        torch.cuda.synchronize()
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        fn()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b))
    return round(sorted(t[5:])[(n-5)//2], 3)


def save(out, args):
    deps.RESULTS.mkdir(exist_ok=True)
    (deps.RESULTS/f"{args.part}_doorway_{args.seed}_{args.grid}.json").write_text(json.dumps(out, indent=1))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=10138)
    parser.add_argument("--grid", type=int, default=72)
    parser.add_argument("--bases", nargs="+", default=["mean", "haar", "linear", "quadratic"])
    parser.add_argument("--cold", type=int, default=5)
    parser.add_argument("--part", choices=("detail", "cost"), default="detail")
    args = parser.parse_args()
    sc.res.initialize()
    case = Case("doorway", args.seed, args.grid//9, coarse=("parent",))
    run = Runtime(case, nets=())
    run.sort_rays()
    path = positions(round(case.scene.scene[2, 2].item()*9), 2.)
    twin = copy.copy(case.scene)
    twin.seed += 999983
    other = sc.ray_list(twin, case.factor)
    full = lambda hits, v: (lambda y: (sc.res.launch(case.kernel, len(hits), hits, v.contiguous(), y, hits.shape[1]), y)[1])(torch.empty_like(v))
    gen = torch.Generator("cuda").manual_seed(5)
    rows = torch.randperm(run.n, generator=gen, device="cuda")[:2048]
    out = dict(vars(args), patch_solver=deps.commit(), patches=run.n, basis={})
    tables = {k: Tables(case, k, run.hits) for k in args.bases}
    for t in tables.values():
        t.build()                                    # recorded build times come from a warm run
    e = case.lamp(path[49]).contiguous()
    ref = case.converge(e)
    for name, t in tables.items():
        out["basis"][name] = dict(functions=t.m, build_ms=t.ms, megabytes=t.memory(), filled=t.filled)
        if args.part == "cost":
            continue
        s = smooth(t, ref)
        q = (ref-s).contiguous()
        z, z2 = full(run.hits, q)[0], full(other, q)[0]
        indirect = full(run.hits, ref)[0]
        d = dict(detail_share=(q.norm()/ref.norm()).item(), missed_share=(z.norm()/indirect.norm()).item(),
            correlation_with_other_rays=((z*z2).sum()/z.norm()/z2.norm()).item(),
            strongest={str(k): v for k, v in strongest(run.hits, q[0], z, (16, 64, 256, 1024), rows).items()},
            one_sided_error=dropped(case, t, e, ref, False), two_sided_error=dropped(case, t, e, ref, True))
        out["basis"][name].update(d)
        print(name, json.dumps(d), flush=True)
    if args.part == "detail":
        save(out, args)
        return
    t = tables["linear"] if "linear" in tables else next(iter(tables.values()))
    s, plain = Solver(t, every=8), Solver(t)
    dark, y = torch.zeros_like(e), torch.empty_like(e)
    s.frame(e)
    def splat(v):
        sc.res.launch(t.k["splat"], len(t.source), t.start, t.rows, t.source, v, s.direct)
    out["stages_ms"] = dict(
        direct_light=gpu(lambda: splat(e)), direct_light_all_dark=gpu(lambda: splat(dark)),
        restrict=gpu(lambda: sc.res.launch(t.k["restrict_cells"], t.cells, s.direct, s.z, t.norm, t.rho, t.dual, s.rhs)),
        coarse_solve=gpu(lambda: s.bounce_all(s.rhs)),
        table_gather=gpu(lambda: s.gather(s.coef, s.direct, s.z, s.w, s.x)),
        frame_no_rays=gpu(lambda: plain.frame(e)), frame_refresh_one_eighth=gpu(lambda: s.frame(e)),
        full_gather=gpu(lambda: sc.res.launch(case.kernel, run.n, run.hits, e, y, run.spp)))
    out["emitters"] = dict(candidates=len(t.source), active=int((e[0, :, 0] > 0).sum()), links=len(t.rows),
                           active_links=int(((t.start[1:]-t.start[:-1])*(e[0, t.source.long(), 0] > 0)).sum()))
    print(json.dumps({k: out[k] for k in ("stages_ms", "emitters")}), flush=True)
    out["links"] = {}
    for keep in (16, 64):
        for _ in range(3):
            start = clock()
            links = t.strongest(keep)
            took = clock()-start
        near = Solver(t, keep=keep)
        near.frame(e)
        out["links"][keep] = dict(build_ms=took, megabytes=links.nbytes/1e6, apply_ms=gpu(lambda: near.local(near.x)))
    print("links", out["links"], flush=True)
    # Transposed list for every patch, in case any surface may emit.
    keep = t.emitters
    t.emitters = torch.ones_like(keep)
    start = clock()
    t.columns()
    out["all_columns"] = dict(ms=clock()-start, megabytes=t.rows.nbytes/1e6)
    t.emitters = keep
    t.columns()
    # Cold: new surfaces, no history. Ray list, tables, one frame from black.
    zero, view, cold = torch.zeros_like(e), case.view.long(), {}
    waves = {**{f"{k}_0": (k, {}) for k in tables}, "linear_1": ("linear", dict(every=1)),
             "linear_n16": ("linear", dict(keep=16)), "linear_n64r": ("linear", dict(keep=64, again=True)),
             "linear_n64r_4g": ("linear", dict(keep=64, again=True, every=4, gate=True))}
    arms = ["cells_1", "cells_2", *(k for k, v in waves.items() if v[0] in tables)]
    for name in arms*args.cold:
        start = clock()
        hits = sc.ray_list(case.scene, case.factor)
        rays = clock()
        if name.startswith("cells"):
            old, case.hits, run.hits = (case.hits, run.hits), hits, hits
            run.build_table()
            run.build_inverse()
            run.build_shape()
            ready = clock()
            x = run.frame(e, zero, METHODS[name])
        else:
            base, options = waves[name]
            fresh = tables[base]
            old_hits, fresh.hits = fresh.hits, hits
            fresh.build()
            solver = Solver(fresh, **options)
            ready = clock()
            x = solver.frame(e)
        sc.res.display((x+e)[0, view])
        end = clock()
        cold.setdefault(name, []).append([end-start, rays-start, ready-rays, end-ready, case.error(x, ref)])
        if name.startswith("cells"):
            case.hits, run.hits = old
        else:
            fresh.hits = old_hits
    out["cold"] = {}
    for name, v in cold.items():
        m = torch.tensor(v)[1:].median(0)[0].tolist() if len(v) > 1 else v[0]
        out["cold"][name] = dict(zip(("total_ms", "ray_list_ms", "tables_ms", "solve_display_ms", "image_error"), m))
        print("cold", name, {k: round(x, 3) for k, x in out["cold"][name].items()}, flush=True)
    print("all columns", out["all_columns"])
    print(json.dumps(out["basis"]))
    save(out, args)


if __name__ == "__main__":
    main()

"""Tune, train and compare. Usage: python bench.py tune|train|solve|render|fallback.

Run only with the machine's single experiment slot. Results from a CPU run are marked and are not GPU estimates.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from fld import cold, hierarchy, relative_residual
from kernels import Multigrid, RedBlack, Solver, converge
from learned import Correction, Starter, loss_fn
from light import direct, path_trace, view
from scenes import FRAMES, HELDOUT, OFF, TRAIN, VALID, Scene

OUT = Path(__file__).parent/"results"
TARGETS = (.05, .01)
STEPS = {"rb": (4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024), "fas": (1, 2, 3, 4, 6, 8, 12, 24)}
STEPS["picard"] = STEPS["fas"]


def wait(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def save(name, args, data):
    OUT.mkdir(exist_ok=True)
    dev = args.device
    head = dict(device=torch.cuda.get_device_name() if dev.type == "cuda" else "cpu", torch=torch.__version__,
                mode="compiled float32 solvers, float64 references")
    (OUT/f"{name}.json").write_text(json.dumps(head | data, indent=1)+"\n", encoding="utf-8")


def load(name):
    return json.loads((OUT/f"{name}.json").read_text(encoding="utf-8"))


def frames(kind, seed, device, count=FRAMES, reference=True):
    """Medium, source and converged solution for each frame."""
    scene, out, phi = Scene(kind, seed, device), [], None
    for f in range(count):
        st, sa = scene.medium(f)
        un = direct(st, scene.lamps(f))
        q = scene.albedo*st*un
        item = dict(st=st, sa=sa, un=un, q=q, albedo=scene.albedo)
        if reference:
            phi, info = converge(st, sa, q, phi)
            if info["residual"] > 1e-4:
                raise RuntimeError(f"No usable reference for {kind} frame {f}: {info}")
            item |= dict(phi=phi, info=info)
        out.append(item)
    return out


def error(phi, item):
    """Relative error of the light scattered by smoke, sigma_s*phi."""
    w = item["st"].double()
    return ((w*(phi.double()-item["phi"])).norm()/(w*item["phi"]).norm()).item()


def field_error(phi, item):
    return ((phi.double()-item["phi"]).norm()/item["phi"].norm()).item()


def valid(phi):
    return bool(torch.isfinite(phi).all() and (phi >= 0).all())


def begin(start, item, last, starter):
    """A new tensor, since the solver works in place. Also returns whether a learned start was accepted."""
    q = item["q"]
    if last is None or start == "cold":
        return cold(q), None
    if start == "scaled":
        return last["phi"]*(q.mean()/last["q"].mean().clamp_min(1e-20)), None
    if start == "learned":
        return starter.start(item, last)
    return last["phi"].clone(), None


@torch.no_grad()
def play(items, method, steps, start, weights=None, first=None, used=None):
    """One pass over a sequence. Frame times cover coarse media, start value, its check and all steps."""
    device = items[0]["q"].device
    last, out, times = first, [], []
    s = Solver(items[0]["q"].shape[2:], device)
    starter = Starter(s, weights) if start == "learned" else None
    for item in items:
        wait(device)
        t = time.perf_counter()
        s.medium(item["st"], item["sa"])
        phi, ok = begin(start, item, last, starter)
        method.steps(s, phi, item["q"], steps)
        wait(device)
        times.append(1e3*(time.perf_counter()-t))
        if used is not None and ok is not None:
            used.append(bool(ok))
        last = dict(phi=phi, before=last["phi"] if last else phi, q=item["q"], st=item["st"])
        out.append(phi)
    return out, times


def opening(item):
    """Shared converged first frame, so warm runs measure motion and not the opening frame."""
    phi = item["phi"].float()
    return dict(phi=phi, before=phi, q=item["q"], st=item["st"])


def make(name, setting):
    return RedBlack(**setting) if name == "rb" else Multigrid(**setting, frozen=name == "picard")


def tune(args):
    """Fixed-budget settings per method and start on training scenes: worst error on moving frames."""
    data = [frames(k, s, args.device, 5) for k, s in TRAIN[:4]]
    grid = {"rb": [dict(omega=w) for w in (1., 1.2, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9)]}
    mg = [dict(pre=a, post=a, omega=w, damp=d) for a, w, d in ((1, 1., 1.), (1, 1.2, 1.), (1, 1.4, 1.), (2, 1., 1.),
                                                               (2, 1.2, 1.))]
    grid |= {"fas": mg, "picard": mg}
    rows, best = [], {}
    for start in ("warm", "cold"):
        best[start], ranks = {}, {}
        for name, settings in grid.items():
            plan = (16, 32, 64, 128, 256, 512) if name == "rb" else (1, 2, 3, 4, 6, 8, 12)
            plan = (8, 12, 16, 24, 32, 48, 64) if (name, start) == ("rb", "warm") else plan
            for setting in settings:
                method, points = make(name, setting), []
                for steps in plan:
                    errs, times = [], []
                    for items in data:
                        out, ms = play(items[1:], method, steps, start, first=opening(items[0]))
                        errs += [error(p, i) if valid(p) else float("inf") for p, i in zip(out, items[1:])]
                        times += ms
                    points.append(dict(steps=steps, worst=max(errs), ms=statistics.median(times)))
                # Fewest steps to 5%, then to 1%. Step counts are free of timing noise.
                need = [min((p["steps"] for p in points if p["worst"] <= g), default=10**6) for g in TARGETS]
                rank = sum(need), min(p["worst"] for p in points)
                if name != "rb":      # V-cycles differ in cost.
                    rank = rank[0]*(setting["pre"]+1), rank[1]
                rows.append(dict(start=start, method=name, setting=setting, points=points))
                if name not in ranks or rank < ranks[name]:
                    ranks[name], best[start][name] = rank, setting
    save("tune", args, dict(scenes=TRAIN[:4], best=best, rows=rows))


@torch.no_grad()
def examples(scenes, args, settings):
    """Start values as the solvers would leave them, not converged ones."""
    out = []
    for kind, seed in scenes:
        items = frames(kind, seed, args.device)
        s = Solver(items[0]["q"].shape[2:], args.device)
        starter = Starter(s, Correction().to(args.device).packed())
        for name, steps in (("fas", 1), ("rb", 8), ("rb", 24)):
            phis, _ = play(items[1:], make(name, settings[name]), steps, "warm", first=opening(items[0]))
            done = [items[0]["phi"].float()]+phis
            for f in range(1, len(items)):
                a, b = items[f-1], items[f]
                last = dict(phi=done[f-1], before=done[max(0, f-2)], q=a["q"], st=a["st"])
                s.medium(b["st"], b["sa"])
                out.append((starter.inputs(b, last), last["phi"].reshape(-1), b["phi"].float().reshape(-1),
                            b["st"].reshape(-1)**2))
    return out


def train(args):
    settings = load("tune")["best"]["warm"]
    data, check = (examples(s, args, settings) for s in (TRAIN, VALID))
    runs, best = [], None
    for seed in range(2):
        torch.manual_seed(seed)
        model = Correction().to(args.device)
        plain = statistics.mean(loss_fn(model, *e).item() for e in check)
        opt = torch.optim.Adam(model.parameters(), 4e-3)
        plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
        t = time.perf_counter()
        for _ in range(args.steps):
            loss = loss_fn(model, *data[torch.randint(len(data), ()).item()])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        with torch.no_grad():
            score = statistics.mean(loss_fn(model, *e).item() for e in check)
        runs.append(dict(seed=seed, valid=score, uncorrected=plain, seconds=time.perf_counter()-t))
        if best is None or score < best[0]:
            best = score, model.packed().tolist()
    save("model", args, dict(train=TRAIN, valid=VALID, examples=len(data), runs=runs, weights=best[1]))


def solve(args):
    best = load("tune")["best"]
    weights = torch.tensor(load("model")["weights"], device=args.device) if (OUT/"model.json").exists() else None
    starts = ("cold", "warm", "scaled")+(("learned",) if weights is not None else ())
    rows, refs = [], []
    for kind, seed in HELDOUT:
        items = frames(kind, seed, args.device)
        # Residuals by the separate PyTorch operator. The last frame again from far above, and by relaxation from below.
        apart = [relative_residual(hierarchy(i["st"].double(), i["sa"].double())[0], i["phi"], i["q"].double())
                 for i in items]
        high = torch.full_like(items[-1]["phi"], 10*items[-1]["phi"].max().item())
        z = items[-1]
        others = {}
        for name, start, m, limit in (("picard_from_above", high, None, 512), ("rb_from_below", None, RedBlack(1.), 20000),
                                      ("rb_from_above", high, RedBlack(1.), 20000)):
            other, info = converge(z["st"], z["sa"], z["q"], start, limit=limit, method=m)
            others[name] = info | dict(field_difference=field_error(other, z), difference=error(other, z))
        refs.append(dict(scene=kind, seed=seed, steps=[i["info"]["steps"] for i in items],
                         worst_residual=max(i["info"]["residual"] for i in items), worst_torch_residual=max(apart), others=others))
        first = opening(items[0])
        jobs = [(m, s, k) for m in STEPS for s in starts for k in STEPS[m]
                if k <= (256 if m == "rb" else 8) or s == "cold"]
        made = {j: dict(ms=[], used=[]) for j in jobs}
        for m in STEPS:                         # Warm up kernels and the allocator.
            for s in starts:
                play(items[1:4], make(m, best["warm"][m]), 2, s, weights, first)
        for turn in range(args.repeats):
            for j in jobs if turn % 2 == 0 else jobs[::-1]:
                name, start, steps = j
                method = make(name, best["cold" if start == "cold" else "warm"][name])
                out, ms = play(items[1:], method, steps, start, weights, first, made[j]["used"])
                made[j]["ms"] += ms
                if turn == 0:
                    made[j] |= {key: [f(p, i) if valid(p) else None for p, i in zip(out, items[1:])]
                                for key, f in (("scattered", error), ("field", field_error))}
        for (name, start, steps), r in made.items():
            row = dict(scene=kind, method=name, start=start, steps=steps, invalid=None in r["field"],
                       ms=statistics.median(r["ms"]), p95=sorted(r["ms"])[int(.95*len(r["ms"]))],
                       accepted=statistics.mean(r["used"]) if r["used"] else None)
            for key in ("field", "scattered"):
                row[key] = [None if v is None else float(f"{v:.3g}") for v in r[key]]
                row["worst_"+key] = None if row["invalid"] else max(row[key])
            rows.append(row)
        print(kind, "done", flush=True)
    equal = []
    for key in ("worst_field", "worst_scattered"):
        for kind, _ in HELDOUT:
            for name in STEPS:
                for start in starts:
                    group = [r for r in rows if (r["scene"], r["method"], r["start"]) == (kind, name, start)]
                    for goal in TARGETS:
                        # Every larger tested step count must pass too, so a lucky dip does not count.
                        ok = []
                        for r in sorted(group, key=lambda r: -r["steps"]):
                            if r[key] is None or r[key] > goal:
                                break
                            ok.append(r)
                        hit = ok[-1] if ok else {}
                        equal.append(dict(metric=key, scene=kind, method=name, start=start, target=goal,
                                          **{k: hit.get(k) for k in ("steps", "ms", "p95", "accepted")},
                                          best=min((r[key] for r in group if r[key] is not None), default=None)))
    save("solve", args, dict(settings=best, equal_error=equal, references=refs, rows=rows))


def image_error(image, truth):
    return ((image-truth).norm()/truth.norm()).item()


@torch.no_grad()
def compare(item, spp, extra=()):
    """Images against path tracing. Single scattering is shared, so only orders two and up differ."""
    st, albedo, un = item["st"], item["albedo"], item["un"]
    cda, info = converge(st, item["sa"], item["q"], kind="cda")
    names = ["fld", "cda"]+[n for n, _ in extra]
    fields = [item["phi"].float(), cda.float()]+[p for _, p in extra]
    single, *multi = view(st, albedo, un, *fields)
    halves = [path_trace(st, albedo, un, spp//2, seed) for seed in (1, 2)]
    traced = (halves[0]+halves[1])/2
    truth = traced.sum(0)
    return dict(share=(traced[1].sum()/truth.sum()).item(), cda_reference=info,
                noise=image_error(halves[0].sum(0), halves[1].sum(0))/2,
                march_check=image_error(single, traced[0]),
                single=image_error(single, truth),
                total={n: image_error(single+m, truth) for n, m in zip(names, multi)},
                multiple={n: image_error(m, traced[1]) for n, m in zip(names, multi)})


def render(args):
    settings, rows = load("tune")["best"]["warm"], []
    for kind, seed in HELDOUT:
        items = frames(kind, seed, args.device)
        first = opening(items[0])
        runs = {f"{m}_warm_{k}": play(items[1:], make(m, settings[m]), k, "warm", first=first)[0]
                for m, k in (("rb", 8), ("rb", 24), ("fas", 1))}
        for f in (OFF, FRAMES-1):
            extra = [(n, out[f-1]) for n, out in runs.items()]
            rows.append(dict(scene=kind, frame=f, reference=items[f]["info"],
                             solver={n: error(p, items[f]) for n, p in extra}, **compare(items[f], args.spp, extra)))
    save("render", args, dict(spp=args.spp, rows=rows))


def fallback(args):
    """Scale one unseen plume from clear to dense. Find where orders two and up stop mattering."""
    rows = []
    for scale in (.01, .02, .05, .1, .2, .5, 1., 2.):
        scene = Scene("thick", 9101, args.device, scale)
        st, sa = scene.medium(OFF)
        un = direct(st, scene.lamps(OFF))
        q = scene.albedo*st*un
        phi, info = converge(st, sa, q)
        item = dict(st=st, sa=sa, un=un, q=q, albedo=scene.albedo, phi=phi)
        depth = st.sum(2)*(12/st.shape[2])
        rows.append(dict(scale=scale, albedo=scene.albedo, reference=info, depth_max=depth.max().item(),
                         depth_mean_in_smoke=depth[depth > .1*depth.max()].mean().item(), **compare(item, args.spp)))
    save("fallback", args, dict(spp=args.spp, rows=rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tune", "train", "solve", "render", "fallback"))
    p.add_argument("--device", type=torch.device, default=torch.device("cuda"))
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--spp", type=int, default=2048)
    args = p.parse_args()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()

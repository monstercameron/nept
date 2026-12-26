"""Tune, train and compare. Usage: python bench.py tune|train|solve|render|fallback. UNTESTED.

Run only with the machine's single experiment slot. Results from a CPU run are marked and are not GPU estimates.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from fld import cold, hierarchy
from kernels import Multigrid, RedBlack, Solver, converge
from learned import Correction, features, loss_fn
from light import direct, path_trace, view
from scenes import FRAMES, HELDOUT, OFF, TRAIN, VALID, Scene

OUT = Path(__file__).parent/"results"
TARGETS = (.05, .01)
STARTS = ("cold", "warm", "scaled")
STEPS = {"rb": (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024), "fas": (1, 2, 3, 4, 6, 8, 12, 24), "picard": (1, 2, 3, 4, 6, 8, 12, 24)}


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


def begin(start, item, last, model):
    """A new tensor. The solver works in place."""
    q = item["q"]
    if last is None or start == "cold":
        return cold(q)
    if start == "scaled":
        return last["phi"]*(q.mean()/last["q"].mean().clamp_min(1e-20))
    return model.start(hierarchy(item["st"], item["sa"]), q, last) if start == "learned" else last["phi"].clone()


@torch.no_grad()
def play(items, method, steps, start, model=None, first=None):
    """One pass over a sequence. Frame times cover hierarchy, start value and all steps."""
    device = items[0]["q"].device
    last, out, times = first, [], []
    s = Solver(items[0]["q"].shape[2:], device)
    for item in items:
        wait(device)
        t = time.perf_counter()
        s.medium(item["st"], item["sa"])
        phi = begin(start, item, last, model)
        method.steps(s, phi, item["q"], steps)
        wait(device)
        times.append(1e3*(time.perf_counter()-t))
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
    """Fixed-budget settings per method on training scenes: warm error on moving frames."""
    data = [frames(k, s, args.device, 5) for k, s in TRAIN[:4]]
    grid = {"rb": [dict(omega=w) for w in (.8, 1., 1.1, 1.2)]}
    mg = [dict(pre=a, post=a, omega=w, damp=d) for a, w, d in ((1, .8, 1.), (1, 1., 1.), (2, 1., 1.), (2, 1., .7),
                                                               (3, .8, 1.))]
    grid |= {"fas": mg, "picard": mg}
    rows, best = [], {}
    for name, settings in grid.items():
        for setting in settings:
            method, points = make(name, setting), []
            for steps in STEPS[name][:7]:
                errs, times = [], []
                for items in data:
                    out, ms = play(items[1:], method, steps, "warm", first=opening(items[0]))
                    errs += [error(p, i) if valid(p) else float("inf") for p, i in zip(out, items[1:])]
                    times += ms
                points.append(dict(steps=steps, worst=max(errs), ms=statistics.median(times)))
            hit = [p["ms"] for p in points if p["worst"] <= .05]
            # Settings that miss 5% rank after all others, by their best error.
            rank = (0, min(hit)) if hit else (1, min(p["worst"] for p in points))
            rows.append(dict(method=name, setting=setting, points=points))
            if name not in best or rank < best[name][0]:
                best[name] = (rank, setting)
    save("tune", args, dict(scenes=TRAIN[:4], best={k: v[1] for k, v in best.items()}, rows=rows))


def examples(scenes, args, settings):
    """Start values as the solvers would leave them, not converged ones."""
    out = []
    for kind, seed in scenes:
        items = frames(kind, seed, args.device)
        for name, steps in (("fas", 1), ("fas", 3), ("rb", 8)):
            phis, _ = play(items[1:], make(name, settings[name]), steps, "warm", first=opening(items[0]))
            done = [items[0]["phi"].float()]+phis
            for f in range(1, len(items)):
                a, b = items[f-1], items[f]
                last = dict(phi=done[f-1], before=done[max(0, f-2)], q=a["q"], st=a["st"])
                x, base, _ = features(hierarchy(b["st"], b["sa"]), b["q"], last)
                out.append((x, base.reshape(-1), b["phi"].float().reshape(-1), b["st"].reshape(-1)**2))
    return out


def train(args):
    settings = load("tune")["best"]
    with torch.no_grad():
        data, check = (examples(s, args, settings) for s in (TRAIN, VALID))
    runs, best = [], None
    for seed in range(3):
        torch.manual_seed(seed)
        model = Correction().to(args.device)
        opt = torch.optim.Adam(model.parameters(), 2e-3)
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
            plain = statistics.mean(loss_fn(Correction().to(args.device), *e).item() for e in check)
        runs.append(dict(seed=seed, valid=score, uncorrected=plain, seconds=time.perf_counter()-t))
        if best is None or score < best[0]:
            best = score, {k: v.tolist() for k, v in model.state_dict().items()}
    save("model", args, dict(train=TRAIN, valid=VALID, runs=runs, weights=best[1]))


def load_model(device):
    model = Correction().to(device)
    model.load_state_dict({k: torch.tensor(v) for k, v in load("model")["weights"].items()})
    return model


def solve(args):
    settings, model = load("tune")["best"], None
    methods = {k: make(k, v) for k, v in settings.items()}
    rows, refs = [], []
    for kind, seed in HELDOUT:
        items = frames(kind, seed, args.device)
        # The same frame from a start that is far too bright, by another method.
        high = torch.full_like(items[-1]["phi"], 10*items[-1]["phi"].max().item())
        other, info = converge(items[-1]["st"], items[-1]["sa"], items[-1]["q"], high, limit=20000, method=RedBlack(1.))
        refs.append(dict(scene=kind, seed=seed, frames=[i["info"] for i in items],
                         other_start=info, other_difference=field_error(other, items[-1])))
        first = opening(items[0])
        jobs = [(m, s, k) for m in methods for s in STARTS for k in STEPS[m]
                if k <= 256 or s == "cold"]
        made = {j: dict(ms=[]) for j in jobs}
        for name, m in methods.items():        # Warm up kernels and the allocator.
            play(items[1:4], m, 2, "warm", model, first)
        for turn in range(args.repeats):
            for j in jobs if turn % 2 == 0 else jobs[::-1]:
                out, ms = play(items[1:], methods[j[0]], j[2], j[1], model, first)
                made[j]["ms"] += ms
                if turn == 0:
                    made[j] |= dict(errors=[error(p, i) if valid(p) else None for p, i in zip(out, items[1:])],
                                    field=[field_error(p, i) if valid(p) else None for p, i in zip(out, items[1:])])
        for (name, start, steps), r in made.items():
            bad = None in r["errors"]
            rows.append(dict(scene=kind, method=name, start=start, steps=steps, invalid=bad,
                             worst=None if bad else max(r["errors"]), errors=r["errors"], field_errors=r["field"],
                             at_off=r["errors"][OFF-1] if kind == "flash_off" else None,
                             ms=statistics.median(r["ms"]), p95=sorted(r["ms"])[int(.95*len(r["ms"]))]))
    equal = []
    for kind, _ in HELDOUT:
        for name in methods:
            for start in STARTS:
                for goal in TARGETS:
                    ok = [r for r in rows if (r["scene"], r["method"], r["start"]) == (kind, name, start)
                          and r["worst"] is not None and r["worst"] <= goal]
                    hit = min(ok, key=lambda r: r["ms"], default=None)
                    equal.append(dict(scene=kind, method=name, start=start, target=goal,
                                      steps=hit and hit["steps"], ms=hit and hit["ms"], p95=hit and hit["p95"]))
    save("solve", args, dict(settings=settings, equal_error=equal, references=refs, rows=rows))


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
    settings, rows = load("tune")["best"], []
    for kind, seed in HELDOUT:
        items = frames(kind, seed, args.device)
        first = opening(items[0])
        runs = {f"{m}_warm_{k}": play(items[1:], make(m, settings[m]), k, "warm", first=first)[0]
                for m, k in (("rb", 8), ("fas", 1), ("fas", 3))}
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
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--spp", type=int, default=2048)
    args = p.parse_args()
    globals()[args.stage](args)


if __name__ == "__main__":
    main()

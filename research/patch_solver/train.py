"""Train per-patch proposals from the residual objective alone.

No converged image or lighting solution is used as a target. Starting states
come from a lamp position alone (cold) or from an unconverged exact-3 solve at
an earlier lamp position (reuse, extrapolate), as in the moving-lamp test.
"""
import argparse
import json
import random
import time

import torch

import scenes as sc
from core import Coarse, Levels, PatchNet, exact3, problem, solve, two_level

TRAIN_SEEDS = range(500000, 500160)
VALID_SEEDS = range(900000, 900032)
CACHE = sc.HERE/"cache"


def stack(items):
    n = max(x.shape[0] for x in items)
    return torch.stack([torch.nn.functional.pad(x, (0, 0)*(x.dim()-1)+(0, n-x.shape[0])) for x in items])


@torch.no_grad()
def room(seed, factor=2, spp=4096, cases=6):
    """One room: dense transport and starting residuals [patch, 3*case]."""
    rng = random.Random(seed+77)
    s = sc.RandomScene(seed, sc.random_layout(seed))
    f = sc.dense(s.rays(factor, spp))
    rho = s.rho.repeat_interleave(factor**2, 0)
    topo = sc.topology(s.room)
    lamp = sc.emitter(s, factor)
    cell = round(s.scene[2, 2].item()*9)
    low, high = -(6-cell)*16, cell*16
    now, earlier, plan = [], [], []
    for c in range(cases):
        step = rng.choice((.5, .5, 1, 2, 4))*rng.choice((-1, 1))
        at = rng.uniform(low+8, high-8)
        now.append(lamp(at)[0])
        earlier += [lamp(at-step)[0], lamp(at-2*step)[0]]
        plan.append((("cold", "reuse", "extrapolate")[c % 3], rng.randint(2, 7), rng.randint(2, 7)))
    # Solve all earlier frames at once. Channels never interact.
    wide = rho.repeat(1, 2*cases)[None]
    prob = problem(lambda v: f@v, wide, Levels(topo, factor))
    trace = []
    solve(prob, wide*(f@torch.cat(earlier, 1)), exact3, 7, trace=trace)
    states = [t[0][0].unflatten(1, (2*cases, 3)) for t in trace]
    rows = []
    for c, (mode, i, j) in enumerate(plan):
        a, b = states[i-1][:, 2*c], states[j-1][:, 2*c+1]
        x = torch.zeros_like(a) if mode == "cold" else a if mode == "reuse" else 2*a-b
        rows.append(rho*(f@(now[c]+x))-x)
    return dict(f=f.cpu(), rho=rho.cpu(), topo=topo, r=torch.cat(rows, 1).cpu())


def load(seeds, factor=2):
    path = CACHE/f"rooms_{factor}"
    items = [torch.load(path/f"{s}.pt", weights_only=False, map_location="cuda") for s in seeds]
    n = max(t["topo"].parents for t in items)*factor**2
    big = torch.zeros(len(items), n, n, device="cuda")
    for i, t in enumerate(items):
        big[i, :len(t["f"]), :len(t["f"])] = t["f"]
    return dict(f=big, rho=stack([t["rho"] for t in items]), topos=[t["topo"] for t in items],
                r=stack([t["r"] for t in items]), factor=factor, n=n//factor**2)


def pick(data, rooms, coarse=None):
    levels = Levels([data["topos"][i] for i in rooms], data["factor"], pad=data["n"])
    f = data["f"][rooms]
    rho = data["rho"][rooms].repeat(1, 1, data["r"].shape[-1]//3)
    fix = None
    if coarse:
        q = data["factor"]**2
        hop = f.unflatten(2, (data["n"], q)).sum(-1).unflatten(1, (data["n"], q)).mean(2)
        fix = Coarse(hop, rho, levels, coarse)
    return problem(lambda v: f@v, rho, levels, fix)


def score(curve):
    """log10 of the residual norm relative to the start, mean over cases and rgb."""
    c = torch.cat(curve, 1)
    return .5*((c[:, 1:]+1e-30)/(c[:, :1]+1e-30)).log10().mean((0, 2))


@torch.no_grad()
def evaluate(data, propose, rounds=4, coarse=None):
    out = []
    rooms = list(range(len(data["topos"])))
    for i in range(0, len(rooms), 16):
        prob = pick(data, rooms[i:i+16], coarse)
        out.append(score(solve(prob, data["r"][rooms[i:i+16]], propose, rounds)[2]))
    return [round(v, 4) for v in torch.stack(out).mean(0).tolist()]


def fit(data, model, updates, rounds=3, batch=8, seed=0, lr=4e-3, coarse=None, tag=""):
    rng = random.Random(seed)
    model = model.cuda()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, lr, updates, pct_start=.1)
    start = time.perf_counter()
    for i in range(updates):
        rooms = rng.sample(range(len(data["topos"])), batch)
        with torch.no_grad():
            prob = pick(data, rooms, coarse)
        curve = solve(prob, data["r"][rooms], model, rounds)[2]
        first = curve[0]
        loss = sum(.5*((c+1e-12*first)/first).log().mean() for c in curve[1:])/rounds
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        plan.step()
        if i == 4 or (i+1) % 50 == 0:
            print(tag, i+1, round(loss.item(), 4), f"{time.perf_counter()-start:.1f}s", flush=True)
    return model.eval()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--kind", choices=["net", "linear"], default="net")
    parser.add_argument("--coarse", choices=["parent", "group"])
    parser.add_argument("--width", type=int, default=24)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--rooms", type=int, default=160)
    args = parser.parse_args()
    torch.manual_seed(7)
    start = time.perf_counter()
    data = load(TRAIN_SEEDS[:args.rooms])
    print("data", round(time.perf_counter()-start, 1), "s", tuple(data["f"].shape), flush=True)
    model = PatchNet(args.width, args.kind == "linear", bool(args.coarse))
    model = fit(data, model, args.updates, args.rounds, coarse=args.coarse, tag=args.name)
    out = sc.HERE/"weights"
    out.mkdir(exist_ok=True)
    torch.save(model.state_dict(), out/f"{args.name}.pt")
    del data
    valid = load(VALID_SEEDS)
    result = dict(vars(args), train_seeds=[TRAIN_SEEDS[0], TRAIN_SEEDS[args.rooms-1]],
                  valid_seeds=[VALID_SEEDS[0], VALID_SEEDS[-1]],
                  parameters=sum(p.numel() for p in model.parameters()),
                  valid_log10_residual=dict(
                      exact3=evaluate(valid, exact3),
                      two_level_parent=evaluate(valid, two_level, coarse="parent"),
                      two_level_group=evaluate(valid, two_level, coarse="group"),
                      model=evaluate(valid, model, coarse=args.coarse)))
    print(json.dumps(result), flush=True)
    (out/f"{args.name}.json").write_text(json.dumps(result, indent=2))

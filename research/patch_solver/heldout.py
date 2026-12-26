"""Error per gather on the project's own rooms, none of which was trained on.

Every method gets the same ray list, start and gather count. The converged
solution of that ray list is computed for scoring only.
"""
import argparse
import json

import torch
from PIL import Image

import scenes as sc
from core import Coarse, Levels, PatchNet, exact3, phi, problem, solve, two_level
from solver import iterate

SEEDS = (10138, 80722)
WEIGHTS = sc.HERE/"weights"


def network(name):
    info = json.loads((WEIGHTS/f"{name}.json").read_text())
    net = PatchNet(info["width"], info["kind"] == "linear", bool(info["coarse"])).cuda().eval()
    net.load_state_dict(torch.load(WEIGHTS/f"{name}.pt", weights_only=True, map_location="cuda"))
    return net, info["coarse"]


def hop_matrix(hits, factor, n):
    """Parent-to-parent transport of the ray list. One pass over the list."""
    q, spp = factor**2, hits.shape[1]
    out = torch.zeros(n*n, device="cuda")
    row = torch.arange(n, device="cuda").repeat_interleave(q)*n
    for i in range(0, len(hits), 8192):
        h = hits[i:i+8192].long()
        index = (row[i:i+8192, None]+h.clamp_min(0)//q).flatten()
        out.scatter_add_(0, index, (h >= 0).float().flatten())
    out = out.view(n, n)
    return (out/out.sum(1, keepdim=True))[None]


class Case:
    def __init__(self, layout, seed, factor, coarse=("parent", "group")):
        sc.configure(layout)
        self.scene = s = sc.LayoutScene(seed, layout)
        self.layout, self.seed, self.factor = layout, seed, factor
        (self.gather, rho, _, _, self.view, missed, self.hits) = s.prepare(factor)
        self.kernel = sc.res.kernels["gather_light"]
        self.rho = rho.contiguous()
        self.lamp = sc.emitter(s, factor)
        self.count = 0
        self.levels = Levels(sc.topology(s.room), factor)
        hop = hop_matrix(self.hits, factor, s.room.count)
        self.fix = {k: Coarse(hop, self.rho, self.levels, k) for k in coarse}
        self.probs = {k: problem(self.transport, self.rho, self.levels, self.fix.get(k)) for k in (None, *coarse)}
        # As in the moving-lamp test: score visible surfaces, never the ceiling.
        self.mask = s.faces[s.base.long()] != 3

    def transport(self, x):
        self.count += 1
        x = x.contiguous()
        y = torch.empty_like(x)
        sc.res.launch(self.kernel, x.shape[1], self.hits, x, y, sc.res.SPP)
        return y

    def residual(self, x, e):
        return self.rho*self.transport(e+x)-x

    def converge(self, e, x=None):
        x = torch.zeros_like(self.rho) if x is None else x
        for _ in range(12):
            r = self.residual(x, e)
            if r.abs().max() < 2e-6:
                return x
            x = x+solve(self.probs["parent"], r, two_level, 3)[0]
        raise RuntimeError(f"not converged {r.abs().max().item()}")

    def seen(self, x):
        return x[0, self.view.long()][self.mask]

    def error(self, x, ref):
        a, b = self.seen(x), self.seen(ref)
        return 100*((a-b).norm()/b.norm()).item()


def methods():
    out = {"exact3": (exact3, None), "two_level_group": (two_level, "group"), "two_level": (two_level, "parent")}
    for path in sorted(WEIGHTS.glob("*.json")):
        out[path.stem] = network(path.stem)
    return out


@torch.no_grad()
def run(layout, factor, seeds, rounds=5, images=False):
    rows = []
    for seed in seeds:
        case = Case(layout, seed, factor)
        cell = round(case.scene.scene[2, 2].item()*9)
        sign = 1 if cell >= 3 else -1
        zero = torch.zeros_like(case.rho)
        step = .5       # same speed as temporal.py, in 1/144 of the wall
        at = 4*sign*step
        ref = {b: case.converge(case.lamp(at-b*sign*step)) for b in (0, 1, 2)}
        e = case.lamp(at)
        starts = {"cold": zero, "reuse": ref[1], "extrapolate": (2*ref[1]-ref[2]).clamp_min(0)}
        for name, x0 in starts.items():
            r0 = case.residual(x0, e)
            first = phi(r0, case.probs[None].weight)
            def add(method, k, gathers, x, r=None):
                y = x.clamp_min(0)
                # Extra gather for scoring only: true residual of the shown image.
                shown = phi(case.residual(y, e), case.probs[None].weight)
                rows.append(dict(layout=layout, seed=seed, grid=9*factor, start=name, method=method,
                    round=k, gathers=gathers, image_error=case.error(y, ref[0]),
                    patch_error=100*((y-ref[0]).norm()/ref[0].norm()).item(),
                    unclamped_error=100*((x-ref[0]).norm()/ref[0].norm()).item(),
                    shown_objective=(shown/first).sqrt().flatten().tolist(),
                    tracked_objective=None if r is None else (phi(r, case.probs[None].weight)/first).sqrt().flatten().tolist(),
                    negative_fraction=(x < 0).float().mean().item(), most_negative=x.min().item()))
            add("start", 0, 1, x0, r0)
            for key, (propose, coarse) in methods().items():
                trace, before = [], case.count
                solve(case.probs[coarse], r0, propose, rounds, trace=trace)
                assert case.count-before == rounds
                for k, (dx, r) in enumerate(trace, 1):
                    add(key, k, k+1, x0+dx, r)
                    # Free extra bounce: r is already known, so x+r costs no gather.
                    add(key+"+bounce", k, k+1, x0+dx+r)
            # The original network: one gather per step, no safeguard.
            shape = lambda x: case.transport(e+x)
            for k, x in enumerate(iterate(shape, case.rho, zero, sc.res.model, rounds+1, initial=x0), 1):
                if k > 1:
                    add("nept_original", k, k, x)
        del case
    return rows


def table(rows, metric="image_error"):
    names = list(dict.fromkeys(r["method"] for r in rows))
    for start in ("cold", "reuse", "extrapolate"):
        print(f"\n{rows[0]['layout']} {rows[0]['grid']} {start}: mean {metric} % by total gathers")
        for m in names:
            v = [r for r in rows if r["method"] == m and r["start"] == start]
            cells = []
            for g in sorted({r["gathers"] for r in v}):
                q = [r[metric] for r in v if r["gathers"] == g]
                cells.append(f"{g}: {sum(q)/len(q):9.4f}")
            print(f"  {m:24s}", "  ".join(cells))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--layout", choices=sc.TEST_LAYOUTS, default="doorway")
    parser.add_argument("--grid", type=int, default=72, choices=(18, 36, 72, 144))
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    sc.res.initialize()
    rows = run(args.layout, args.grid//9, SEEDS, args.rounds)
    out = sc.HERE/"results"
    out.mkdir(exist_ok=True)
    (out/f"heldout_{args.layout}_{args.grid}.json").write_text(json.dumps(rows, indent=1))
    table(rows)

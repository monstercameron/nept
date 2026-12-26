"""CUDA version of core.solve. One frame of a method is one captured graph.

A method is a list of rounds. "full" rounds use the ray list once. "cell"
rounds move whole parent cells and use the per-patch hit table instead, which
gives exactly the same transport for such a direction.
"""
from types import SimpleNamespace

import torch

import scenes as sc
from core import problem
from heldout import Case, WEIGHTS, network

NAMES = ("lit", "begin", "parents", "propose", "add_cells", "accumulate", "solve3", "advance", "judge",
         "boundary", "shorten", "commit", "finish", "histogram", "gather_cells", "expand")


def full(rule, k):
    return [("full", rule)]*k


METHODS = {
    # name: (rounds, bounce on the last known residual)
    **{f"exact3_{k+1}": (full("exact3", k), False) for k in (1, 2, 3, 4, 5)},
    **{f"exact3b_{k+1}": (full("exact3", k), True) for k in (1, 2, 3, 4, 5, 7)},
    **{f"net_{k+1}": (full("net", k), False) for k in (1, 2, 3)},
    **{f"netb_{k+1}": (full("net", k), True) for k in (1, 2, 3)},
    **{f"longb_{k+1}": (full("net_long", k), True) for k in (1, 2, 3)},
    **{f"wideb_{k+1}": (full("net_wide", k), True) for k in (1, 2, 3)},
    **{f"linearb_{k+1}": (full("linear", k), True) for k in (1, 2, 3)},
    **{f"net_coarseb_{k+1}": (full("net_coarse", k), True) for k in (1, 2)},
    **{f"twolevelb_{k+1}": (full("two_level", k), True) for k in (1, 2, 3)},
    # One full gather per frame. Everything else uses the hit table.
    "cells_1": ([("cell", "inverse")], True),
    "cells_2": ([("cell", "inverse"), ("full", "two_level")], True),
    **{f"cellmean{k}_1": ([("cell", "mean")]*k, True) for k in (2, 4, 6)},
    **{f"cellnet{k}_1": ([("cell", "net")]*k, True) for k in (2, 4)},
    "bounce_1": ([], True),
    # Strict: x stays nonnegative inside the solve and nothing unmeasured is
    # shown, so the displayed image itself has the tracked objective.
    **{f"exact3s_{k+1}": (full("exact3", k), "strict") for k in (2, 3, 5)},
    **{f"nets_{k+1}": (full("net", k), "strict") for k in (2, 3)},
    "cellss_1": ([("cell", "inverse")], "strict"),
    "cellss_2": ([("cell", "inverse"), ("full", "two_level")], "strict"),
}
GATHERS = {k: 1+sum(kind == "full" for kind, _ in v[0]) for k, v in METHODS.items()}


class Runtime:
    def __init__(self, case, nets=("net", "linear", "net_coarse", "net_long", "net_wide")):
        self.case, self.n = case, case.rho.shape[1]
        self.cells = case.scene.room.count
        self.spp = case.hits.shape[1]
        # Each network width gets its own compiled proposal kernel.
        code = (f"#define BOX_COUNT 1\n#define PARENTS {self.cells}\n#define FACTOR2 {case.factor**2}\n"
                +"".join((p).read_text()+"\n" for p in (sc.res.ROOT/"classic.cu", sc.res.ROOT/"refine.cu", sc.HERE/"patch.cu")))
        self.k = {name: torch.cuda._compile_kernel(code, name) for name in NAMES}
        self.wide = {24: self.k["propose"], 48: torch.cuda._compile_kernel("#define WIDTH 48\n"+code, "propose")}
        self.gather = case.kernel
        self.hits = case.hits
        self.blocks = -(-self.n//256)
        self.rho = case.rho.contiguous()
        prob, topo = case.probs[None], case.levels
        self.prob, self.levels = prob, topo
        self.shape, self.a_shape = prob.shape.contiguous(), prob.a_shape.contiguous()
        self.seen = prob.seen.contiguous()
        self.shared = torch.cat([prob.rho_mean.flatten(), topo.grouped(topo.parent(self.rho)).flatten()]).contiguous()
        self.table = torch.empty(self.cells, self.n, dtype=torch.uint16, device="cuda")
        self.build_table()
        self.build_inverse()
        self.weights = {}
        for key in nets:
            if (WEIGHTS/f"{key}.json").exists():
                net, _ = network(key)
                width = 24 if net.linear else net.net[0].out_features
                flat = torch.cat([p.detach().flatten() for p in net.parameters()]).contiguous()
                self.weights[key] = (flat, int(net.linear), width)
        new = lambda *s: torch.zeros(*s, device="cuda")
        self.b = SimpleNamespace(**{k: torch.zeros_like(self.rho) for k in ("x", "r", "p", "ap", "z", "d", "gd", "y", "out")},
            partial=new(self.blocks, 30), partial3=new(self.blocks, 3), alpha=new(9), value=new(3).double(),
            after=new(3).double(), reject=new(3), share=new(3)+1, means=new(3, self.cells, 3), zero=new(self.cells, 3))

    def build_table(self):
        sc.res.launch(self.k["histogram"], self.n, self.case.hits, self.table, self.n, self.spp)

    def build_inverse(self):
        """Dense inverse of the cell system, rgb x cells x cells, from the hit table."""
        q = self.case.factor**2
        hop = self.table.view(self.cells, self.cells, q).to(torch.int32).sum(-1).t().float()
        hop /= hop.sum(1, keepdim=True)
        rho = self.levels.parent(self.rho)[0].t()
        eye = torch.eye(self.cells, device="cuda")
        self.inverse = (torch.linalg.inv(eye-rho[..., None]*hop)-eye).contiguous()

    def build_shape(self):
        """The one setup gather of exact-3: transport of the room-wide shape."""
        y = torch.empty_like(self.shape)
        self.trace(self.shape, y)
        self.a_shape = (self.shape-self.rho*y).contiguous()
        self.seen = (y/self.shape.sum(1, keepdim=True)*self.n).contiguous()

    def sort_rays(self):
        """Order each patch's own hits by patch index. Same rays, better cache use."""
        self.hits = torch.cat([h.sort(1)[0] for h in self.case.hits.split(16384)]).contiguous()

    def run(self, name, count, *args):
        sc.res.launch(self.k[name], -(-count//256), *args)

    def trace(self, x, y):
        sc.res.launch(self.gather, self.n, self.hits, x, y, self.spp)

    def correction(self, base):
        """Coarse solve on parent means. `base` 1 leaves out the plain residual."""
        m = self.b.means[0]
        inv = torch.bmm(self.inverse, m.t()[..., None])[..., 0].t()
        return (inv if base else inv+m).contiguous()

    def cell_fields(self):
        l, m = self.levels, self.b.means
        rp, pp, zp = m[0:1], m[1:2], m[2:3]
        rg, pg, zg = (l.grouped(v) for v in (rp, pp, zp))
        return torch.stack([rp, l.neighbours(rp), rg, l.room(rp).expand_as(rp), pp, pg, zp, zg], -1)[0].contiguous()

    def proposal(self, kind, rule, k):
        b, n = self.b, self.n
        if rule == "exact3":
            return b.r
        learned = rule in self.weights
        self.sum_parents(b.r, b.p, b.z, 3 if learned else 1)
        if rule == "mean":
            self.run("expand", n, b.means[0].contiguous(), b.d, n)
        elif rule == "inverse":
            self.run("expand", n, self.correction(0), b.d, n)
        elif rule == "two_level":
            self.run("add_cells", n, b.r, self.correction(1), b.d, n)
        else:
            weights, linear, width = self.weights[rule]
            unit = (torch.linalg.vector_norm(b.r[0], dim=0)/self.n**.5).clamp_min(1e-20).contiguous()
            fix = self.correction(1) if rule == "net_coarse" else b.zero
            sc.res.launch(self.wide[width], -(-3*n//256), b.r, b.p, b.z, self.rho, self.seen, self.cell_fields(), self.shared,
                     unit, weights, fix, b.d, 3*n, k, linear)
            if kind == "cell":
                self.sum_parents(b.d, b.d, b.d, 1)
                self.run("expand", n, b.means[0].contiguous(), b.d, n)
        return b.d

    def sum_parents(self, a, b, c, fields):
        sc.res.launch(self.k["parents"], self.cells, a, b, c, self.b.means, fields)

    def frame(self, e, x0, method):
        """Lighting for emission e from guess x0. Returns the shown, clamped x."""
        rounds, bounce = method
        strict = bounce == "strict"
        b, n = self.b, self.n
        self.run("lit", 3*n, e, x0, b.y, 3*n)
        self.trace(b.y, b.gd)
        b.x.copy_(x0)
        self.run("begin", 3*n, self.rho, b.gd, x0, b.r, b.p, b.ap, b.z, 3*n)
        for k, (kind, rule) in enumerate(rounds):
            d = self.proposal(kind, rule, k)
            if strict:
                # Constrain the direction before it is traced, then cap the step.
                low = -b.x
                if kind == "cell":
                    low = low.unflatten(1, (self.cells, -1)).amax(2).repeat_interleave(self.case.factor**2, 1)
                d = torch.maximum(d, low).contiguous()
            if kind == "full":
                self.trace(d, b.gd)
            else:
                # The direction is constant per cell, so its first patch has the value.
                self.run("gather_cells", n, self.table, d[0, ::self.case.factor**2].contiguous(), b.gd, n)
            self.run("accumulate", n, self.rho, b.r, d, b.gd, self.a_shape, b.ap, b.partial, n)
            sc.res.launch(self.k["solve3"], 1, b.partial, b.alpha, b.value, self.blocks)
            self.run("advance", n, b.alpha, self.rho, b.r, d, b.gd, self.shape, self.a_shape,
                     b.p, b.ap, b.partial3, n)
            sc.res.launch(self.k["judge"], 1, b.partial3, b.value, b.reject, b.after, self.blocks)
            if strict:
                self.run("boundary", n, b.x, b.p, b.partial3, n)
                sc.res.launch(self.k["shorten"], 1, b.partial3, b.share, self.blocks)
            else:
                b.share.fill_(1.)
            self.run("commit", 3*n, b.reject, b.share, b.x, b.r, b.p, b.ap, b.z, 3*n)
        self.run("finish", 3*n, b.x, b.r, b.out, int(bounce is True), 3*n)
        return b.out

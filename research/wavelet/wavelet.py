"""Diffuse light from two-level transport tables instead of a full ray-list gather.

x = rho*F(e+x), F given by the shared ray list. P holds a few basis functions
per 9-grid cell, M their dual, Q = I-PM. The frame solves

    x = rho*(F e + F P M x + z),     z ~ F Q x

F e visits emitting patches only. F P is an exact integer table. M x has a
small dense system whose inverse is stored, so all bounces are included. z comes
from the strongest patch links, from full rays on 1/every of the patches per
frame, from both, or is zero.
"""
from math import gcd
from time import perf_counter

import torch

import deps  # noqa: F401
import scenes as sc


class Kernels(dict):
    """Compiled on first use."""
    def __init__(self, code):
        self.code = code

    def __missing__(self, name):
        self[name] = torch.cuda._compile_kernel(self.code, name)
        return self[name]


def basis(name, f):
    """Integer functions on the f x f patches of a cell, mutually orthogonal."""
    a = 2*torch.arange(f)-(f-1)
    u, v, one = a.repeat_interleave(f), a.repeat(f), torch.ones(f*f, dtype=torch.long)
    if name == "mean":
        rows = [one]
    elif name == "linear":                  # two vanishing moments
        rows = [one, u, v]
    elif name == "haar":                    # one more Haar level: means of the four quarters
        rows = [one, u.sign(), v.sign(), u.sign()*v.sign()]
    elif name == "quadratic":
        s = a.square()*3-(f*f-1)            # discrete Legendre, exact integers
        s = s//gcd(*s.tolist())
        rows = [one, u, v, s.repeat_interleave(f), s.repeat(f), u*v]
    phi = torch.stack(rows)
    gram = phi@phi.T
    assert torch.equal(gram, torch.diag(gram.diagonal()))
    return phi.int(), phi/gram.diagonal()[:, None]


def clock():
    torch.cuda.synchronize()
    return 1000*perf_counter()


class Tables:
    """Everything that depends on surfaces and albedo only."""
    def __init__(self, case, name="linear", hits=None, emitters=None, inverse=True):
        self.case, self.name = case, name
        self.hits = case.hits if hits is None else hits
        self.n, self.f2, self.spp = case.rho.shape[1], case.factor**2, self.hits.shape[1]
        self.cells = self.n//self.f2
        phi, dual = basis(name, case.factor)
        self.phi, self.dual = phi.cuda().contiguous(), dual.float().cuda().contiguous()
        self.m = len(phi)
        # u*v reaches 49 per hit on 8x8 patches, too much for 16 bits near corners.
        self.dtype, entry = (torch.int32, "int") if name == "quadratic" else (torch.int16, "short")
        code = f"#define ENTRY {entry}\n#define CELLS {self.cells}\n#define MOMENTS {self.m}\n#define F2 {self.f2}\n"+(deps.HERE/"wavelet.cu").read_text()
        self.k = Kernels(code)
        self.rho = case.rho.contiguous()
        # Any patch may be listed. The moving lamp only ever covers the ceiling.
        self.emitters = (case.scene.faces.repeat_interleave(self.f2) == 3) if emitters is None else emitters
        self.k["project_rays"]                       # keep compilation out of the build times
        self.build(inverse)

    def build(self, inverse=True):
        self.ms = {}
        def lap(key, start):
            self.ms[key] = clock()-start
        start = clock()
        dense = self.project()
        lap("ray projection", start)
        start = clock()
        self.compress(dense)
        lap("visible blocks", start)
        start = clock()
        self.couple(dense)
        lap("cell coupling", start)
        del dense
        if inverse:
            start = clock()
            self.invert()
            lap("cell inverse", start)
        start = clock()
        self.columns()
        lap("emitter columns", start)

    def project(self):
        table = torch.empty(self.cells, self.m, self.cells, self.f2, dtype=self.dtype, device="cuda")
        self.norm = torch.empty(self.n, device="cuda")
        worst = torch.zeros(1, dtype=torch.int32, device="cuda")
        sc.res.launch(self.k["project_rays"], self.n, self.hits, self.phi, table, self.norm, worst, self.n, self.spp)
        if worst.item():
            raise OverflowError(f"{self.name}: a table entry of {worst.item()} does not fit 16 bits")
        return table                                    # source, moment, receiving cell, patch

    def compress(self, table):
        see = (table[:, 0] != 0).any(-1).T              # receiving cell, source
        to, source = see.nonzero(as_tuple=True)
        self.seen = source.int().contiguous()
        self.ptr = torch.cat([see.new_zeros(1, dtype=torch.long), see.sum(1).cumsum(0)]).int().contiguous()
        self.data = torch.cat([table[s, :, t] for s, t in zip(source.split(16384), to.split(16384))]).contiguous()
        self.filled = len(source)/self.cells**2

    def couple(self, table):
        """M F P, the transport between basis coefficients. Independent of albedo."""
        scale = self.dual[:, None]*self.norm.view(self.cells, self.f2)       # moment, cell, patch
        size = self.cells*self.m
        out = torch.empty(size, self.cells, self.m, device="cuda")
        for j in range(0, self.cells, 64):
            out[:, j:j+64] = torch.einsum("kcq,jlcq->ckjl", scale, table[j:j+64].float()).flatten(0, 1)
        self.hop = out.flatten(1)

    def invert(self):
        rho = self.rho[0, ::self.f2].T.repeat_interleave(self.m, 1)          # rgb, coefficient
        a = torch.eye(self.hop.shape[0], device="cuda")-rho[..., None]*self.hop
        self.inverse = torch.linalg.inv(a).contiguous()

    def columns(self):
        """The ray list by emitting patch: which patches have a ray that ends there."""
        source = self.emitters.nonzero()[:, 0]
        slot = torch.full((self.n+1,), -1, dtype=torch.int32, device="cuda")
        slot[source+1] = torch.arange(len(source), dtype=torch.int32, device="cuda")
        rows, slots = [], []
        for i in range(0, self.n, 8192):
            s = slot[self.hits[i:i+8192]+1]
            at = (s >= 0).nonzero(as_tuple=True)
            rows.append((at[0]+i).int())
            slots.append(s[at])
        slots, order = torch.cat(slots).sort(stable=True)
        self.rows = torch.cat(rows)[order].contiguous()
        self.start = torch.searchsorted(slots.contiguous(), torch.arange(len(source)+1, dtype=torch.int32, device="cuda")).int().contiguous()
        self.source = source.int().contiguous()

    def strongest(self, keep):
        """The `keep` patches that catch most of each patch's rays, with their hit counts."""
        assert self.n < 2**18 and self.spp < 2**13
        out = torch.empty(keep, self.n, dtype=torch.int32, device="cuda")
        for i in range(0, self.n, 2048):
            h = self.hits[i:i+2048].long()+1
            count = torch.zeros(len(h), self.n+1, dtype=torch.int32, device="cuda")
            count.scatter_add_(1, h, torch.ones_like(h, dtype=torch.int32))
            value, patch = count[:, 1:].topk(keep, 1)
            out[:, i:i+2048] = (value*2**18+patch).T
        return out.contiguous()

    def memory(self):
        return {k: v.nbytes/1e6 for k, v in dict(blocks=self.data, inverse=self.inverse, coupling=self.hop,
                emitter_columns=self.rows).items()}


class Solver:
    """One frame: lamp in, reflected light out.

    every=0      never touches the ray list, z = 0
    every=k      full rays on 1/k of the patches, kept in z ("cells": whole cells at a time)
    sample=k     no z, 1/k of the rays on every patch (two-level Monte Carlo)
    gate         forget z when direct light changes by more than half within one frame
    keep=k       z from the k strongest patch links of every patch, no history
    keep, every  links give the current part of z, refreshed rows store only the rest
    again        solve once more with the new z
    direct       "columns" is exact, "tables" sends the lamp through the cell basis too
    """
    def __init__(self, tables, every=0, again=False, direct="columns", whole=False, sample=0, gate=False, keep=0):
        self.gate, self.keep = gate, keep
        self.links = tables.strongest(keep) if keep else None
        self.t, self.every, self.again, self.mode, self.samples = tables, every, again, direct, sample
        self.unit = tables.f2 if whole else 1
        self.units = -(-(tables.cells if whole else tables.n)//max(every, 1))*self.unit
        new = lambda: torch.zeros_like(tables.rho).contiguous()
        self.direct, self.before, self.z, self.w, self.x, self.out, self.fine = (new() for _ in range(7))
        assert not (keep and every) or again         # the rest is measured against the second solve
        self.rest = new() if keep else self.z        # what survives from frame to frame
        self.rhs = torch.zeros(tables.cells, tables.m, 3, device="cuda")
        self.phase = torch.zeros(1, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()                     # frames may run on another stream

    def coefficients(self, x):
        t = self.t
        return torch.einsum("kq,cqr->ckr", t.dual, x[0].view(t.cells, t.f2, 3)).contiguous()

    def full(self, x):
        y = torch.empty_like(x)
        sc.res.launch(self.t.case.kernel, self.t.n, self.t.hits, x.contiguous(), y, self.t.spp)
        return y

    def reset(self, x):
        """Start from a known solution, as every other method does with its history."""
        self.phase.zero_()
        self.before.zero_()                          # zero means no earlier frame to compare with
        self.rest.zero_()
        if self.every:
            smooth, zero = torch.empty_like(x), torch.zeros_like(x)
            self.gather(self.coefficients(x), zero, zero, smooth, torch.empty_like(x))
            missed = self.full(x)-smooth
            if self.keep:
                self.local(x)
                missed -= self.z
            self.rest.copy_(missed)

    def split(self, x):
        t = self.t
        sc.res.launch(t.k["detail"], -(-t.n//256), x, self.coefficients(x), t.phi, self.fine, t.n)

    def local(self, x):
        """z = rest + strongest links applied to the detail of x, out = x with that light added."""
        t = self.t
        self.split(x)
        sc.res.launch(t.k["strongest"], -(-t.n//256), self.links, t.norm, self.fine, t.rho, x, self.rest, self.z,
                      self.out, self.keep, t.n)

    def gather(self, coef, direct, z, w, x):
        t = self.t
        sc.res.launch(t.k["gather_blocks"], -(-t.n//256), t.ptr, t.seen, t.data, coef, t.norm, direct, z, t.rho, w, x, t.n)

    def bounce_all(self, rhs):
        """(I - M rho F P)^-1 on basis coefficients, per colour."""
        return torch.bmm(self.t.inverse, rhs.flatten(0, 1).T[..., None])[..., 0].T.contiguous()

    def solve(self, extra=None):
        t = self.t
        sc.res.launch(t.k["restrict_cells"], t.cells, self.direct, self.z, t.norm, t.rho, t.dual, self.rhs)
        rhs = self.rhs.flatten(0, 1)
        if extra is not None:
            rhs = rhs+t.rho[0, ::t.f2].repeat_interleave(t.m, 0)*(t.hop@extra)
        self.coef = self.bounce_all(rhs.view(t.cells, t.m, 3))
        self.gather(self.coef if extra is None else (self.coef+extra).contiguous(), self.direct, self.z, self.w, self.x)

    def frame(self, e):
        t, extra = self.t, None
        self.direct.zero_()
        if self.mode == "columns":
            sc.res.launch(t.k["splat"], len(t.source), t.start, t.rows, t.source, e, self.direct)
        else:
            extra = self.coefficients(e).flatten(0, 1).contiguous()
        if self.gate:
            size, change = self.direct.square().sum(), (self.direct-self.before).square().sum()
            self.rest.mul_((change < .25*size) | (self.before.amax() == 0))
            self.before.copy_(self.direct)
        if self.keep:
            self.z.copy_(self.rest)
        self.solve(extra)
        self.out.copy_(self.x)
        if self.keep:
            self.local(self.x)
            if self.again:
                self.solve(extra)
                self.out.copy_(self.x)
        if self.samples:
            self.split(self.x)
            sc.res.launch(t.k["sample"], t.n, t.hits, self.phase, self.fine, t.rho, self.x, self.out, t.spp, self.samples, t.n)
            self.phase.add_(1)
        elif self.every:
            sc.res.launch(t.k["refresh"], self.units, t.hits, t.norm, self.phase, self.direct, t.rho,
                          self.x, self.w, self.rest, self.out, t.spp, self.every, self.unit, t.n)
            self.phase.add_(1).remainder_(self.every)
            if self.again and not self.keep:
                self.solve(extra)
                self.out.copy_(self.x)
        return self.out.clamp_min(0)

"""Shared-gather solvers. Arrays are [room, patch, RGB], padded patches are zero.

Unknown x is reflected radiance: x = rho*F(e+x). Its residual is
r(x) = rho*F(e+x) - x and for any direction d, r(x+d) = r(x) - A d with
A d = d - rho*F d. One gather therefore gives A d, and the residual of every
combination of stored directions is known without tracing anything.
"""
from types import SimpleNamespace

import torch
from torch import nn

FIELDS = 11     # candidate directions weighted by the network
INPUTS = 17


class Levels:
    """Averages over 9-grid parents, neighbouring parents, 3x3 groups and the room."""
    def __init__(self, topo, factor, pad=None):
        topos = topo if isinstance(topo, list) else [topo]
        n = pad or max(t.parents for t in topos)
        g = max(t.groups for t in topos)
        b = len(topos)
        self.factor, self.n, self.b = factor, n, b
        self.near = torch.arange(n, device="cuda")[:, None].expand(b, n, 4).clone()
        self.down = torch.zeros(b, g, n, device="cuda")
        self.group = torch.zeros(b, n, dtype=torch.long, device="cuda")
        self.mask = torch.zeros(b, n, 1, device="cuda")
        for i, t in enumerate(topos):
            self.near[i, :t.parents] = t.near
            self.group[i, :t.parents] = t.group
            self.down[i, t.group, torch.arange(t.parents, device="cuda")] = 1
            self.mask[i, :t.parents] = 1
        self.down /= self.down.sum(-1, keepdim=True).clamp_min(1)
        self.count = self.mask.sum(1, keepdim=True)
        self.fine_mask = self.mask.repeat_interleave(factor**2, 1)

    def parent(self, x):
        return x.unflatten(1, (self.n, self.factor**2)).mean(2)

    def neighbours(self, p):
        i = self.near.flatten(1)[..., None].expand(-1, -1, p.shape[-1])
        return p.gather(1, i).unflatten(1, (self.n, 4)).mean(2)

    def grouped(self, p):
        q = self.down@p
        return q.gather(1, self.group[..., None].expand(-1, -1, p.shape[-1]))*self.mask

    def room(self, p):
        return p.sum(1, keepdim=True)/self.count

    def up(self, p):
        return p.repeat_interleave(self.factor**2, 1)


class PatchNet(nn.Module):
    """Shared per-patch, per-channel rule. Starts as d = r, which is exact-3.

    The output is a set of bounded weights on residual and motion averages, so
    the proposal scales with the light level and is zero at the solution.
    `linear` drops the network and learns one constant weight set per round.
    """
    def __init__(self, width=24, linear=False, coarse=False, rounds=4):
        super().__init__()
        self.linear, self.coarse, self.rounds = linear, coarse, rounds
        if linear:
            self.w = nn.Parameter(torch.zeros(rounds, FIELDS))
        else:
            self.net = nn.Sequential(nn.Linear(INPUTS, width), nn.SiLU(),
                                     nn.Linear(width, width), nn.SiLU(), nn.Linear(width, FIELDS))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def fields(self, s):
        l, r, p, z = s.levels, s.r, s.p, s.z
        rp, pp, zp = l.parent(r), l.parent(p), l.parent(z)
        rg, pg = l.grouped(rp), l.grouped(pp)
        room = l.room(rp).expand_as(rp)
        return [r, l.up(rp), l.up(l.neighbours(rp)), l.up(rg), l.up(room), p, l.up(pp),
                l.up(pg), z, l.up(zp), l.up(l.grouped(zp))]

    def forward(self, s, k):
        f = torch.stack(self.fields(s), -1)
        gain = 8*s.rho[..., None]
        if self.linear:
            w = self.w[min(k, self.rounds-1)]
        else:
            u = s.unit[..., None]
            h = f/u
            h = h/(1+h.abs())
            # Albedo, seen albedo and round number. No position, scene or patch ids.
            rho, seen = s.rho, s.seen
            extra = torch.stack([rho, seen, s.rho_mean.expand_as(rho), s.rho_group,
                                 torch.full_like(rho, k/3), (s.p != 0).float()], -1)
            w = self.net(torch.cat([h, extra], -1))
        w = w.tanh()
        d = s.r + (f*w*torch.cat([torch.ones_like(gain), gain.expand(*gain.shape[:-1], FIELDS-1)], -1)).sum(-1)
        if self.coarse:
            d = d + s.fix
        return d*s.levels.fine_mask


def problem(transport, rho, levels, coarse=None):
    """Per-surface setup. Costs one gather, repeated only when surfaces change."""
    m = levels.fine_mask
    mean = levels.room(levels.parent(rho))
    shape = rho/(1-mean)
    carried = transport(shape)
    seen = carried/shape.sum(1, keepdim=True)*m.sum(1, keepdim=True)
    group = levels.up(levels.grouped(levels.parent(rho)))
    return SimpleNamespace(transport=transport, rho=rho, levels=levels, shape=shape,
        a_shape=(shape-rho*carried), weight=m/rho.clamp_min(1e-4), rho_mean=mean,
        seen=seen, rho_group=group, coarse=coarse)


def spd_solve(a, b):
    """Closed-form Cholesky for the 1, 2 or 3 stored directions. No GPU sync."""
    n = b.shape[-1]
    l = [[None]*n for _ in range(n)]
    y, x = [None]*n, [None]*n
    for i in range(n):
        for j in range(i+1):
            v = a[..., i, j]-sum(l[i][k]*l[j][k] for k in range(j))
            l[i][j] = v.clamp_min(1e-12).sqrt() if i == j else v/l[j][j]
        y[i] = (b[..., i]-sum(l[i][k]*y[k] for k in range(i)))/l[i][i]
    for i in reversed(range(n)):
        x[i] = (y[i]-sum(l[k][i]*x[k] for k in range(i+1, n)))/l[i][i]
    return torch.stack(x, -1)


def minimise(q, r, weight):
    """Coefficients minimising sum(weight*(r-sum_i a_i q_i)^2), per channel."""
    q = torch.stack(q, -1)                                   # room patch rgb dir
    g = torch.einsum("bpci,bpc,bpcj->bcij", q, weight, q).double()
    b = torch.einsum("bpci,bpc,bpc->bci", q, weight, r).double()
    d = g.diagonal(dim1=-2, dim2=-1).clamp_min(1e-30).sqrt()
    # Unit diagonal, tiny ridge. A zero direction becomes an inert unit row.
    h = g/d[..., None]/d[..., None, :]+1e-7*torch.eye(len(q[0, 0, 0]), device=r.device, dtype=torch.double)
    return (spd_solve(h, b/d)/d).float()


def phi(r, weight):
    return (weight*r.square()).double().sum(1, keepdim=True)


def solve(prob, r, propose, rounds, x=None, trace=None):
    """Return (change of x, residual, phi curve). `propose(state, k)` gives d.

    Each round uses exactly one gather. r is the starting residual.
    """
    zero = torch.zeros_like(r)
    s = SimpleNamespace(r=r, p=zero, z=zero, rho=prob.rho, levels=prob.levels,
                        seen=prob.seen, rho_mean=prob.rho_mean, rho_group=prob.rho_group)
    a_p, dx = zero, zero
    curve = [phi(r, prob.weight)]
    n = prob.levels.fine_mask.sum(1, keepdim=True)
    for k in range(rounds):
        s.unit = ((s.r.square().sum(1, keepdim=True)+1e-30)/n).sqrt()
        s.fix = prob.coarse(s.r) if prob.coarse else None
        d = propose(s, k)
        a_d = d-prob.rho*prob.transport(d)
        dirs, images = [d, prob.shape, s.p], [a_d, prob.a_shape, a_p]
        # The first round has no last move.
        if k == 0:
            dirs, images = dirs[:2], images[:2]
        a = minimise(images, s.r, prob.weight)
        step = sum(a[..., i][:, None]*v for i, v in enumerate(dirs))
        a_step = sum(a[..., i][:, None]*v for i, v in enumerate(images))
        new = s.r-a_step
        value = phi(new, prob.weight)
        # Reject the channel unless its measured objective went down.
        ok = (value <= curve[-1]) & value.isfinite()
        step, a_step = torch.where(ok, step, 0.), torch.where(ok, a_step, 0.)
        new = torch.where(ok, new, s.r)
        curve.append(torch.where(ok, value, curve[-1]))
        s.z = s.r            # previous residual
        s.r, s.p, a_p = new, step, a_step
        dx = dx+step
        if trace is not None:
            trace.append((dx, new))
    return dx, s.r, curve


def exact3(s, k):
    return s.r


def two_level(s, k):
    """Hand-built control: residual plus an exact solve on the parent cells."""
    return s.r+s.fix


class Coarse:
    """Galerkin solve on parent cells or 3x3 groups, with a stored inverse.

    Built from the same ray list. Rebuilt only when geometry or albedo changes.
    """
    def __init__(self, hop, rho, levels, cells="parent"):
        # hop[b,n,n]: mean over the patches of parent i of the fraction reaching j
        l = levels
        self.l, self.cells = l, cells
        rp = l.parent(rho[..., :3])
        t = hop
        if cells == "group":
            one = (l.down > 0).float()
            t = (l.down@hop)@one.transpose(1, 2)
            rp = l.down@rp
        eye = torch.eye(t.shape[-1], device=rho.device)
        a = eye-rp.transpose(1, 2)[..., None]*t[:, None]
        self.inv = torch.linalg.inv(a)-eye                 # room rgb n n

    def __call__(self, r):
        l = self.l
        p = l.parent(r)
        if self.cells == "group":
            p = l.down@p
        # Extra lamp cases sit in further channels, three at a time.
        q = p.unflatten(-1, (-1, 3))
        y = torch.einsum("bcij,bjkc->bikc", self.inv, q).flatten(2)
        if self.cells == "group":
            y = y.gather(1, l.group[..., None].expand(-1, -1, y.shape[-1]))*l.mask
        return l.up(y)

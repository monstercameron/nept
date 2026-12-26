"""Differentiable twin of the learned cycle in solve.h, used only for training.

Arrays are [batch, channel, height, width]. test_gradient.py checks that this
matches the C++ version step for step.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from native import NET_SIZE

NF, NH, NO = 15, 16, 4


def nbr(v, wx, wy):
    fx, fy = v*wx, v*wy
    return (F.pad(v[..., 1:]*wx[..., :-1], (0, 1))+F.pad(fx[..., :-1], (1, 0))
            + F.pad(v[..., 1:, :]*wy[..., :-1, :], (0, 0, 0, 1))+F.pad(fy[..., :-1, :], (0, 0, 1, 0)))


def diagonal(a, wx, wy):
    return 1/(a+wx+wy+F.pad(wx[..., :-1], (1, 0))+F.pad(wy[..., :-1, :], (0, 0, 1, 0)))


def even(v):
    return F.pad(v, (0, v.shape[-1] % 2, 0, v.shape[-2] % 2))


def restrict(v):
    return F.avg_pool2d(even(v), 2)*4


def coarsen(a, wx, wy, mix, scale):
    """Series conductance between coarse centres (mix=1) or scaled crossing edges (mix=0)."""
    def edge(w):
        w = F.pad(even(w), (1, 2))                       # columns 2X+1 cross between coarse cells
        l, m, r = w[..., 1:-2], w[..., 2:-1], w[..., 3:]
        l, m, r = l[..., ::2], m[..., ::2], r[..., ::2]
        half = lambda v: torch.where(v > 0, .5/v.clamp_min(1e-30), 0.)
        s = torch.where(m > 0, 1/(1/m.clamp_min(1e-30)+half(l)+half(r)), 0.)
        c = mix*s+(1-mix)*scale*m
        return c[..., ::2, :]+c[..., 1::2, :]
    return restrict(a), edge(wx), edge(wy.transpose(-1, -2)).transpose(-1, -2)


def up(v, like):
    return v.repeat_interleave(2, -1).repeat_interleave(2, -2)[..., :like.shape[-2], :like.shape[-1]]


def rgb(a, b):
    return (a*b).sum(1, keepdim=True)


def cosr(ab, aa, bb):
    return ab/(aa*bb+1e-30).sqrt()


def part(a, b):
    return a/(a+b+1e-15)


def root(v):
    return (v+1e-30).sqrt()          # finite derivative at zero


class Smoother(nn.Module):
    """Per-pixel mix of coarse correction, two Jacobi hops and the previous move."""
    def __init__(self, constant=False, history=True):
        super().__init__()
        self.constant, self.history = constant, history
        self.net = nn.Sequential(nn.Linear(NF, NH), nn.LeakyReLU(.1), nn.Linear(NH, NH),
                                 nn.LeakyReLU(.1), nn.Linear(NH, NO))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.base = nn.Parameter(torch.tensor([1., .9, .5, 0.]))
        self.register_buffer("range", torch.tensor([.8, 1., 1., .5]))

    def forward(self, f):
        if self.constant:
            return self.base.expand(*f.shape[:-1], NO)
        return self.base+self.range*F.softsign(self.net(f))

    def export(self):
        """Flat array in the order solve.h expects."""
        out = []
        for m in self.net:
            if isinstance(m, nn.Linear):
                out += [m.weight, m.bias]
        out += [self.base, self.range*(0 if self.constant else 1)]
        p = torch.cat([v.detach().reshape(-1) for v in out]).cpu().numpy().astype(np.float32)
        assert len(p) == NET_SIZE
        return p


class Solver:
    """Holds the coarse operators for a batch and performs guarded steps."""
    def __init__(self, a, wx, wy, min_size=2048, coarse=24, mix=0., scale=.7, pre=0):
        self.q, self.sweeps, self.pre = [(a, wx, wy, diagonal(a, wx, wy))], coarse, pre
        while a.shape[-1]*a.shape[-2] > min_size:
            a, wx, wy = coarsen(a, wx, wy, mix, scale)
            self.q.append((a, wx, wy, diagonal(a, wx, wy)))

    def apply(self, v, l=0):
        a, wx, wy, d = self.q[l]
        return v/d-nbr(v, wx, wy)

    def sweep(self, g, l, count, back=False):
        """Red-black Gauss-Seidel from zero, then optionally the same in reverse."""
        a, wx, wy, d = self.q[l]
        h, w = g.shape[-2:]
        red = ((torch.arange(h, device=g.device)[:, None]+torch.arange(w, device=g.device)) % 2 == 0)
        e = torch.zeros_like(g)
        for mask in [red, ~red]*count+[~red, red]*(count*back):
            e = torch.where(mask, (nbr(e, wx, wy)-g)*d, e)
        return e

    def features(self, l, z, m, u, hist):
        a, wx, wy, d = self.q[l]
        s, zp = hist if hist is not None else (torch.zeros_like(z),)*2
        zz, mm, uu, ss, pp = (rgb(v, v) for v in (z, m, u, s, zp))
        lz, one = root(zz), torch.ones_like(a)
        f = [a*d, (a*d).sqrt().sqrt(), F.pad(wx[..., :-1], (1, 0))*d, wx*d,
             F.pad(wy[..., :-1, :], (0, 0, 1, 0))*d, wy*d,
             cosr(rgb(z, m), zz, mm), part(lz, root(mm)), cosr(rgb(z, u), zz, uu), part(lz, root(uu)),
             one*(l == 0), cosr(rgb(z, s), zz, ss), part(root(ss), lz),
             cosr(rgb(z, zp), zz, pp), part(root(pp), lz)]
        return torch.cat(f, 1).movedim(1, -1)

    def cycle(self, g, net, hist=None):
        if len(self.q) == 1:                             # single level: local information only
            a, wx, wy, d = self.q[0]
            z = -g*d
            m, old = nbr(z, wx, wy)*d, hist if net.history else None
            c = net(self.features(0, z, m, torch.zeros_like(z), old)).movedim(-1, 1)
            e = z*c[:, 1:2]+m*c[:, 2:3]
            return e if old is None else e+old[0]*c[:, 3:]
        gs, first = [g], []
        for l in range(len(self.q)-1):
            r = gs[-1]
            if self.pre:
                first.append(self.sweep(r, l, self.pre))
                r = r+self.apply(first[-1], l)
            gs.append(restrict(r))
        e = self.sweep(gs[-1], -1, self.sweeps, self.pre > 0)
        for l in range(len(self.q)-2, -1, -1):
            a, wx, wy, d = self.q[l]
            u = up(e, gs[l])
            v = u+first[l] if self.pre else u
            z = (nbr(v, wx, wy)-gs[l])*d-v
            m = nbr(z, wx, wy)*d
            old = hist if l == 0 and net.history else None
            c = net(self.features(l, z, m, u, old)).movedim(-1, 1)
            e = u*c[:, :1]+z*c[:, 1:2]+m*c[:, 2:3]
            if old is not None:
                e = e+old[0]*c[:, 3:]
            if self.pre:
                e = e+first[l]
        return e

    def step(self, x, g, net, state=None):
        """One guarded step. state is (last move s, A s, last scaled gradient)."""
        dot = lambda p, q: (p*q).sum((1, 2, 3), keepdim=True)
        d = self.cycle(g, net, None if state is None else (state[0], state[2]))
        q = self.apply(d)
        gd, dq, beta = dot(g, d), dot(d, q), 0.
        den = dq
        if state is not None:
            ds = dot(d, state[1])
            beta = -ds/(dot(state[0], state[1])+1e-30)
            den = dq+beta*ds
        alpha = -gd/den.clamp_min(1e-30)
        s, As = alpha*d, alpha*q
        if state is not None:
            s, As = s+alpha*beta*state[0], As+alpha*beta*state[1]
        return x+s, g+As, (s, As, g*self.q[0][3])

"""Torch twin of the native geometry, features and per-vertex network. Used for training only.

The loss never sees a solved path: it is a monotone function of E = 1/2 |dL/du|^2 after the learned
displacement, optionally after a few differentiable Newton steps (`lookahead`).
"""
import ctypes as C

import numpy as np
import torch
import torch.nn as nn

from scenes import HALF, K, SCENES, Net

RING = np.array([[.12, 0], [-.12, 0], [0, .12], [0, -.12], [.2, .2], [-.2, .2], [.2, -.2], [-.2, -.2]])
REACH = .35


def surface(S, u, v, hess=True):
    """S [..., 67], u and v [...]. Height, gradient and Hessian."""
    kx, ky, ph, a = S[..., 3:3 + K], S[..., 3 + K:3 + 2 * K], S[..., 3 + 2 * K:3 + 3 * K], S[..., 3 + 3 * K:]
    q = kx * u[..., None] + ky * v[..., None] + ph
    s, c, g, m = a * q.sin(), a * q.cos(), S[..., 2], S[..., 1]
    h = S[..., 0] + .5 * m * (u * u + v * v) + g * s.sum(-1)
    hu, hv = m * u + g * (c * kx).sum(-1), m * v + g * (c * ky).sum(-1)
    if not hess:
        return h, hu, hv
    return h, hu, hv, m - g * (s * kx * kx).sum(-1), -g * (s * kx * ky).sum(-1), m - g * (s * ky * ky).sum(-1)


class Problem:
    """A batch of chains with one scene's topology. S [B,k,67], D and L [B,3]."""

    def __init__(self, name, S, D, L):
        d = SCENES[name]
        self.name, self.S, self.D, self.L, self.k = name, S, D, L, len(d["surf"])
        self.n = torch.tensor(d["n"], dtype=S.dtype)
        self.refl = torch.tensor(d["refl"], dtype=S.dtype)

    def take(self, i):
        return Problem(self.name, self.S[i], self.D[i], self.L[i])

    def points(self, x, h):
        return torch.cat([self.D[:, None], torch.stack([x[..., 0], x[..., 1], h], -1), self.L[:, None]], 1)

    def system(self, x, hess=True):
        g = surface(self.S, x[..., 0], x[..., 1], hess)
        P, k, n = self.points(x, g[0]), self.k, self.n[:, None]
        d = P[:, 1:] - P[:, :-1]
        il = 1 / d.norm(dim=-1, keepdim=True)
        w = d * il
        q = n[:-1] * w[:, :-1] - n[1:] * w[:, 1:]
        T = torch.zeros(*x.shape, 3, dtype=x.dtype)  # tangents dp/du, dp/dv
        T[..., 0, 0] = T[..., 1, 1] = 1
        T = torch.cat([T[..., :2], torch.stack([g[1], g[2]], -1)[..., None]], -1)
        c = torch.einsum("bkac,bkc->bka", T, q)
        if not hess:
            return c
        s = (n * il)[..., 0]
        a, b = torch.einsum("bkac,bkc->bka", T, w[:, :-1]), torch.einsum("bkac,bkc->bka", T, w[:, 1:])
        H = torch.stack([g[3], g[4], g[4], g[5]], -1).reshape(*x.shape, 2)
        M = T @ T.transpose(-1, -2)
        s0, s1 = s[:, :-1, None, None], s[:, 1:, None, None]
        Jd = q[..., 2, None, None] * H + (s0 + s1) * M - s0 * a[..., None] * a[..., None, :] - s1 * b[..., None] * b[..., None, :]
        Ju = torch.zeros_like(Jd)
        if k > 1:
            Ju[:, :-1] = -s1[:, :-1] * (T[:, :-1] @ T[:, 1:].transpose(-1, -2) - b[:, :-1, :, None] * a[:, 1:, None, :])
        return c, Jd, Ju


def energy(c):
    return .5 * c.square().sum((-1, -2))


def newton(c, Jd, Ju):
    """Exact step -J^-1 C, zero where the system is singular."""
    B, k = c.shape[:2]
    J = torch.zeros(B, k, 2, k, 2, dtype=c.dtype)
    for i in range(k):
        J[:, i, :, i] = Jd[:, i]
        if i + 1 < k:
            J[:, i, :, i + 1], J[:, i + 1, :, i] = Ju[:, i], Ju[:, i].transpose(-1, -2)
    dx, info = torch.linalg.solve_ex(J.reshape(B, 2 * k, 2 * k), -c.reshape(B, 2 * k, 1))
    dx = dx.reshape(B, k, 2)
    return torch.where(((info == 0) & dx.isfinite().all(-1).all(-1))[:, None, None], dx, torch.zeros_like(dx))


def clip(d, cap):
    return d * (cap / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1)


class Vertex(nn.Module):
    """One network shared by every vertex, chain length and scene type."""

    def __init__(self, width=32, ring=True):
        super().__init__()
        self.ring = torch.tensor(RING if ring else RING[:0], dtype=torch.float32)
        self.F, self.W = 18 + 2 * len(self.ring), width
        self.a, self.b, self.m = nn.Linear(self.F, width), nn.Linear(width, width), nn.Linear(width, width)
        self.out = nn.Linear(width, 3)
        nn.init.zeros_(self.out.weight)
        self.out.bias.data = torch.tensor([3., 0, 0])  # starts as the clipped Newton step

    def features(self, p, x, c, Jd, Ju):
        """Order must match propose() in manifold.cpp."""
        nc = clip(newton(c, Jd, Ju), REACH)
        rho = c.square().mean((-1, -2), keepdim=True).sqrt() + 1e-12
        Jl = torch.zeros_like(Ju)
        Jl[:, 1:] = Ju[:, :-1].transpose(-1, -2)
        one = torch.ones(*x.shape[:2], 1, dtype=x.dtype)
        f = [c / rho, rho.log() * .2 * one, Jd.flatten(-2)[..., [0, 1, 3]].asinh(), Jl.flatten(-2).asinh(), Ju.flatten(-2).asinh(),
             nc / REACH, p.refl[:, None] * one, (p.n[1:] - p.n[:-1])[:, None] * one]
        if len(self.ring):
            y = x[:, :, None] + self.ring.to(x)
            h, hu, hv = surface(p.S[:, :, None], y[..., 0], y[..., 1], False)
            P = p.points(x, surface(p.S, x[..., 0], x[..., 1], False)[0])
            V = torch.cat([y, h[..., None]], -1)
            a, b = V - P[:, :-2, None], P[:, 2:, None] - V
            r = p.n[:-1, None, None] * a / a.norm(dim=-1, keepdim=True) - p.n[1:, None, None] * b / b.norm(dim=-1, keepdim=True)
            f.append(4 * torch.stack([r[..., 0] + r[..., 2] * hu, r[..., 1] + r[..., 2] * hv], -1).flatten(-2))
        return torch.cat(f, -1), nc

    def forward(self, p, x, system=None):
        with torch.no_grad():
            f, nc = self.features(p, x, *(system or p.system(x)))
        v = self.b(self.a(f).relu()).relu()
        k = p.k
        if k > 1:
            near = torch.zeros_like(v)
            near[:, 1:] += v[:, :-1]
            near[:, :-1] += v[:, 1:]
            count = torch.full((k, 1), 2., dtype=v.dtype)
            count[0] = count[-1] = 1
            near = near / count
        else:
            near = torch.zeros_like(v)
        o = self.out(v + self.m(near).relu())
        return o[..., :1].sigmoid() * nc + REACH * o[..., 1:].tanh()

    def native(self):
        """(ctypes struct, arrays it points to). Keep the arrays alive while the struct is used."""
        w = np.concatenate([np.concatenate([l.weight.detach().numpy().T.ravel(), l.bias.detach().numpy()])
                            for l in (self.a, self.b, self.m, self.out)]).astype(np.float32)
        s = np.ascontiguousarray(self.ring.numpy(), np.float64).copy()
        ptr = lambda a: a.ctypes.data_as(C.c_void_p).value
        return Net(0, self.F, self.W, 3, len(s), REACH, ptr(w), ptr(s) if len(s) else None), (w, s)


class Gradient(nn.Module):
    """Control that follows NeDO's published recipe: current and previous residual, previous step, one
    message pass, a per-vertex direction and one learned global scale. No curvature and no linear solve."""

    def __init__(self, width=64):
        super().__init__()
        self.W = width
        self.enc = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.msg = nn.Sequential(nn.Linear(width, width), nn.SiLU())
        self.dir = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 2))
        self.scale = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1))

    def start(self, x):
        return dict(c=torch.zeros_like(x), d=torch.zeros_like(x), s=torch.full((len(x), 1, 1), .05))

    def forward(self, c, m):
        rho = c.square().mean((-1, -2), keepdim=True).sqrt() + 1e-12
        v = self.enc(torch.cat([c / rho, (m["c"] / rho).clamp(-20, 20), m["d"] / m["s"]], -1))
        near = torch.zeros_like(v)
        if v.shape[1] > 1:
            near[:, 1:] += .5 * v[:, :-1]
            near[:, :-1] += .5 * v[:, 1:]
        v = v + self.msg(near)
        s = (m["s"].log() + 2 * self.scale(v.mean(1, keepdim=True)).tanh()).clamp(-14, 0).exp()
        dx = s * self.dir(v)
        return dx, dict(c=c.detach(), d=dx.detach(), s=s.detach())

    def native(self):
        flat = lambda l: np.concatenate([l.weight.detach().numpy().T.ravel(), l.bias.detach().numpy()])
        layers = (self.enc[0], self.enc[2], self.msg[0], self.dir[0], self.dir[1], self.dir[3], self.scale[0], self.scale[2])
        w = np.concatenate([flat(l) for l in layers]).astype(np.float32)
        return Net(1, 6, self.W, 2, 0, 0., w.ctypes.data_as(C.c_void_p).value, None), (w,)

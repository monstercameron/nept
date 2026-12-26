"""Compiled solvers on preallocated grids. Same equation as fld.Level, which stays as an independent check."""
from pathlib import Path

import torch

from fld import H, TINY, cold

CODE = (Path(__file__).parent/"fld.cu").read_text(encoding="utf-8")
CACHE = {}


def kernel(name, dtype):
    key = name, dtype
    if key not in CACHE:
        CACHE[key] = torch.cuda._compile_kernel(f"#define T {'double' if dtype == torch.float64 else 'float'}\n{CODE}", name)
    return CACHE[key]


class Grid:
    def __init__(self, shape, h, dtype, device):
        self.shape, self.h, self.n = shape, h, shape[0]*shape[1]*shape[2]
        for name in ("st", "sa", "D", "phi", "old", "q", "r"):
            setattr(self, name, torch.zeros(1, 1, *shape, dtype=dtype, device=device))


class Solver:
    """Fields are (1, 1, X, Y, Z). phi is updated in place."""

    def __init__(self, shape, device, dtype=torch.float32, kind="lp", wall=2.):
        self.dtype, self.classic, self.wall = dtype, int(kind == "cda"), wall
        self.grids, h = [], H
        while True:
            self.grids.append(Grid(shape, h, dtype, device))
            if any(n % 2 for n in shape):
                break
            shape, h = tuple(n//2 for n in shape), 2*h

    def run(self, name, n, *args):
        if any(isinstance(a, torch.Tensor) and a.dtype != self.dtype for a in args):
            raise TypeError(f"{name} needs {self.dtype}")
        kernel(name, self.dtype)((((n+255)//256), 1, 1), (256, 1, 1), list(args))

    def medium(self, st, sa):
        g = self.grids[0]
        g.st, g.sa = st, sa
        for a, b in zip(self.grids, self.grids[1:]):
            self.run("down", b.n, a.st, a.sa, b.st, b.sa, b.sa, *b.shape)

    def coef(self, g, phi):
        self.run("coefficient", g.n, phi, g.st, g.D, *g.shape, g.h, self.classic)

    def relax(self, g, phi, q, sweeps, omega, frozen=0):
        for _ in range(sweeps):
            for color in (0, 1):
                self.run("relax", g.n, phi, g.D, q, g.st, g.sa, *g.shape, g.h, self.wall, color, float(omega),
                         int(frozen), self.classic)

    def balance(self, g, phi, q, r, build):
        self.run("balance", g.n, phi, g.D, q, g.sa, r, *g.shape, g.h, self.wall, build)

    def residual(self, phi, q):
        g = self.grids[0]
        self.coef(g, phi)
        self.balance(g, phi, q, g.r, 0)
        return g.r

    def relative(self, phi, q):
        return (self.residual(phi, q).norm()/q.norm().clamp_min(TINY)).item()

    def cycle(self, m, phi, q, i=0):
        """One V-cycle. D on this grid must match phi on entry."""
        g = self.grids[i]
        if i == len(self.grids)-1:
            return self.relax(g, phi, q, m.bottom, m.omega, m.frozen)
        c = self.grids[i+1]
        self.relax(g, phi, q, m.pre, m.omega, m.frozen)
        if not m.frozen:
            self.coef(g, phi)
        self.balance(g, phi, q, g.r, 0)
        self.run("down", c.n, g.r, phi, c.r, c.old, c.phi, *c.shape)
        if m.frozen:
            self.run("down", c.n, g.D, g.D, c.D, c.D, c.D, *c.shape)
        else:
            self.coef(c, c.phi)
        self.balance(c, c.phi, c.q, c.r, 1)
        self.cycle(m, c.phi, c.q, i+1)
        self.run("up", g.n, c.phi, c.old, phi, *g.shape, float(m.damp))
        if not m.frozen:
            self.coef(g, phi)
        self.relax(g, phi, q, m.post, m.omega, m.frozen)


class RedBlack:
    name = "rb"

    def __init__(self, omega=1.):
        self.omega = omega

    def steps(self, s, phi, q, n):
        s.coef(s.grids[0], phi)
        s.relax(s.grids[0], phi, q, n, self.omega)


class Multigrid:
    def __init__(self, pre=1, post=1, omega=1., bottom=8, frozen=False, damp=1.):
        self.pre, self.post, self.omega, self.bottom, self.damp = pre, post, omega, bottom, damp
        self.frozen, self.name = frozen, "picard" if frozen else "fas"

    def steps(self, s, phi, q, n):
        for _ in range(n):
            s.coef(s.grids[0], phi)
            s.cycle(self, phi, q)


@torch.no_grad()
def converge(st, sa, q, start=None, tol=1e-8, limit=256, kind="lp", method=None):
    """Float64 reference by lagged-coefficient multigrid. Returns phi and how well it converged."""
    st, sa, q = st.double(), sa.double(), q.double()
    if not q.any():
        return torch.zeros_like(q), dict(residual=0., steps=0)
    s = Solver(q.shape[2:], q.device, torch.float64, kind)
    s.medium(st, sa)
    m, phi, n = method or Multigrid(3, 3, .8, frozen=True), cold(q) if start is None else start.double().clone(), 0
    each = 16 if limit <= 4096 else 256
    while n < limit:
        m.steps(s, phi, q, each)
        n += each
        if s.relative(phi, q) <= tol:
            break
    return phi, dict(residual=s.relative(phi, q), steps=n)

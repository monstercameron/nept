"""CUDA drivers for the robust solvers, built on the parent study's multigrid solver."""
import re

import torch

import robust                                                     # sets the import path  # noqa: F401
import gpu
import native

NAMES = "k_reweight k_split k_dual k_primal".split()


def source(name):
    text = [(native.HERE/f).read_text() for f in ("common.h", "solve.h")]
    head = re.split(r"^(?=K k_)", (native.HERE/"gpu.cu").read_text(), flags=re.M)[0]
    body = "\n".join(text).replace("#pragma once", "")
    body = "\n".join(l for l in body.splitlines() if not l.startswith('#include "'))
    return body+"\n"+head+(native.HERE/"l1"/"robust.cu").read_text()


def kernels():
    """Parent kernels without the network pass, plus the robust ones."""
    k = gpu.Kernels(names=[n for n in gpu.NAMES if n != "k_net"])
    k.k.update({n: torch.cuda._compile_kernel(source(n), n) for n in NAMES})
    return k


class Robust(gpu.Solver):
    """Solves by plan, so that `record` of the parent class captures any method.

    ("irls", ((steps, delta), ...))         delta=None means plain weighted L2
    ("admm", outers, steps, kappa, first)
    ("pdhg", iterations, omega)
    """
    def __init__(self, k, w, h, cfg=None):
        super().__init__(k, w, h, cfg or native.config(**robust.V22))
        v = lambda *s: torch.zeros(*s, device="cuda")
        self.P2, self.gx2, self.gy2 = v(h, w, 3), v(h, w, 3), v(h, w, 3)
        self.a2, self.wx2, self.wy2 = v(h, w), v(h, w), v(h, w)
        self.d = [v(h, w, 3) for _ in range(3)]
        self.keep = []                                            # graph replays read these constants

    def constant(self, *values):
        t = torch.tensor(values, dtype=torch.float32, device="cuda")
        self.keep.append(t)
        return t

    def record(self, p, plan):
        self.const = self.constant(*{"irls": lambda: [d or 0 for _, d in plan[1]],
                                     "admm": lambda: [plan[3]], "pdhg": lambda: [plan[2]]}[plan[0]]())
        torch.cuda.synchronize()                                  # constants must land before another stream reads them
        return super().record(p, plan)

    def solve(self, p, plan, x):
        x.copy_(p["P"])
        getattr(self, plan[0])(p, x, *plan[1:])
        return x

    def irls(self, p, x, plan):
        n, w, h = self.w*self.h, self.w, self.h
        hist = "H" in p
        for i, (steps, delta) in enumerate(plan):
            q = p
            if delta is not None:
                self.k("k_reweight", n, x, p["P"], p["H"] if hist else p["P"], p["Gx"], p["Gy"], p["a"],
                       p["b"] if hist else p["a"], p["wx"], p["wy"], self.P2, self.a2, self.wx2, self.wy2, w, h,
                       self.const, i, int(hist))
                q = dict(P=self.P2, Gx=p["Gx"], Gy=p["Gy"], a=self.a2, wx=self.wx2, wy=self.wy2)
            else:
                assert not hist, "merge the history first: cases.merge"
            self.setup(q, x)
            for j in range(steps):
                self.step(x, j == 0)

    def admm(self, p, x, outers, steps, kappa, first=2):
        n, w, h = self.w*self.h, self.w, self.h
        for d in self.d:
            d.zero_()
        self.setup(p, x)
        for j in range(first):
            self.step(x, j == 0)
        for _ in range(outers):
            self.k("k_split", n, x, p["P"], p["Gx"], p["Gy"], p["a"], p["wx"], p["wy"], *self.d,
                   self.P2, self.gx2, self.gy2, w, h, self.const)
            # Same weights, new targets: only the gradient and the search history change.
            self.k("k_gradient", n, x, self.P2, self.gx2, self.gy2, self.q[0], self.g[0], w, h)
            self.ctl.zero_()
            self.s.zero_()
            self.As.zero_()
            for j in range(steps):
                self.step(x, j == 0)

    def pdhg(self, p, x, iters, omega):
        n, w, h = self.w*self.h, self.w, self.h
        bar, yx, yy = self.d
        bar.copy_(x)
        yx.zero_()
        yy.zero_()
        for _ in range(iters):
            self.k("k_dual", n, bar, p["Gx"], p["Gy"], p["wx"], p["wy"], yx, yy, w, h, self.const)
            self.k("k_primal", n, x, bar, p["P"], p["a"], p["wx"], p["wy"], yx, yy, w, h, self.const)


def on_cpu(p, plan):
    """The same plan on the CPU build, for the agreement test."""
    if plan[0] == "irls":
        return robust.irls(p, plan[1])
    if plan[0] == "admm":
        return robust.admm(p, plan[1], plan[2], plan[3], *plan[4:])
    return robust.pdhg(p, plan[1], plan[2])

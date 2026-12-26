"""CUDA driver. The kernels run the same per-pixel code as the CPU build."""
import re
from time import perf_counter

import numpy as np
import torch

from native import HERE, TALLY


def source(name, net=None):
    """Only the requested kernel is kept, which makes run-time compilation much faster."""
    traced = name in ("k_gbuffer", "k_sample")
    files = [(HERE/f).read_text() for f in ("common.h", "trace.h" if traced else "solve.h")]
    head, *kernels = re.split(r"^(?=K k_)", (HERE/"gpu.cu").read_text(), flags=re.M)
    kernel, = (k for k in kernels if k.startswith(f"K {name}("))
    body = "\n".join(files).replace("#pragma once", "")
    body = "\n".join(l for l in body.splitlines() if not l.startswith('#include "'))
    p = np.zeros(1) if net is None else net
    table = "__constant__ float NETP[]={"+",".join(f"{v:.9e}f" for v in p)+"};\n"
    return body+"\n"+table+head+kernel


NAMES = """k_gbuffer k_sample k_init k_diag k_coarsen k_gradient k_restrict k_restrict_residual k_half
k_coarse k_jacobi k_z k_net k_dots k_control k_step""".split()


def sync():
    torch.cuda.synchronize()
    return perf_counter()*1e3


class Kernels:
    def __init__(self, net=None, names=NAMES):
        self.k = {n: torch.cuda._compile_kernel(source(n, net), n) for n in names}

    def __call__(self, name, n, *args, blocks=None):
        self.k[name](grid=(blocks or (n+255)//256, 1, 1), block=(256, 1, 1), args=list(args))


def scene_tensor(s):
    return torch.frombuffer(bytearray(bytes(s)), dtype=torch.uint8).cuda()


def gbuffer(k, scene, w, h):
    out = [torch.zeros(h, w, 3, device="cuda") for _ in range(4)]
    k("k_gbuffer", w*h, scene, *out, w, h)
    return out


def sample(k, scene, pos, nrm, spp, seed, grad, chunk=8):
    h, w = pos.shape[:2]
    t = torch.zeros(h, w, TALLY, device="cuda")
    for j in range(0, spp, chunk):
        k("k_sample", w*h, scene, pos, nrm, t, w, h, j, min(chunk, spp-j), seed, int(grad))
    return t


class Solver:
    """Allocates once, then solves any problem of the same size."""
    def __init__(self, k, w, h, cfg):
        self.k, self.w, self.h, self.c = k, w, h, cfg
        v = lambda n, c: torch.zeros(n, c, device="cuda")
        self.size, cw, ch = [(w, h)], w, h
        while cfg.method and cw*ch > cfg.min_size and cw > 2 and ch > 2:
            cw, ch = (cw+1)//2, (ch+1)//2
            self.size.append((cw, ch))
        self.q, self.e = ([v(a*b, c) for a, b in self.size] for c in (4, 3))
        self.g = [v(a*b, 3) for a, b in self.size]
        self.z = [v(a*b, 3) for a, b in self.size] if cfg.method == 2 else None
        n = w*h
        self.s, self.As, self.Ad = v(n, 3), v(n, 3), v(n, 3)
        self.none = v(((w+1)//2)*((h+1)//2), 3)          # zero coarse correction for one-level runs
        self.zold = v(n, 3) if cfg.method == 2 and cfg.history else self.s
        self.blocks = min(256, (n+255)//256)
        self.part = torch.zeros(3*self.blocks, device="cuda")
        self.ctl = torch.zeros(4, dtype=torch.float64, device="cuda")
        self.stream = torch.cuda.Stream()
        self.mode = torch.tensor([cfg.mix, cfg.scale], device="cuda")

    def cycle(self, first):
        k, c, L = self.k, self.c, self.size
        if c.method == 0:
            return k("k_jacobi", self.w*self.h, self.e[0], self.q[0], self.g[0], self.w*self.h)
        if c.method == 2 and len(L) == 1:
            k("k_jacobi", self.w*self.h, self.z[0], self.q[0], self.g[0], self.w*self.h)
            return k("k_net", self.w*self.h, self.e[0], self.z[0], self.q[0], self.none, self.s, self.zold, self.w,
                     self.h, 1, int(bool(c.history) and not first), 0)
        for l in range(len(L)-1):
            (w, h), (cw, ch) = L[l], L[l+1]
            if c.pre:
                for j in range(c.pre):
                    for color in (0, 1):
                        k("k_half", (w+1)//2*h, self.e[l], self.q[l], self.g[l], self.g[l], w, h, color, 0,
                          int(j == 0 and color == 0))
                k("k_restrict_residual", cw*ch, self.g[l], self.e[l], self.q[l], self.g[l+1], w, h)
            else:
                k("k_restrict", cw*ch, self.g[l], self.g[l+1], w, h)
        k("k_coarse", 1, self.e[-1], self.q[-1], self.g[-1], *L[-1], c.coarse, int(c.pre > 0), blocks=1)
        for l in range(len(L)-2, -1, -1):
            w, h = L[l]
            e, q, g, up = self.e[l], self.q[l], self.g[l], self.e[l+1]
            if c.method == 1:
                k0 = int(c.pre > 0)
                for j in range(c.post):
                    k("k_half", (w+1)//2*h, e, q, g, up, w, h, k0, int(j == 0), int(j == 0 and not c.pre))
                    k("k_half", (w+1)//2*h, e, q, g, up, w, h, 1-k0, 0, 0)
            else:
                k("k_z", w*h, self.z[l], e, q, g, up, w, h, int(c.pre > 0))
                k("k_net", w*h, e, self.z[l], q, up, self.s, self.zold, w, h, int(l == 0),
                  int(l == 0 and bool(c.history) and not first), int(c.pre > 0))

    def setup(self, p, x):
        k, w, h, n = self.k, self.w, self.h, self.w*self.h
        k("k_init", n, self.q[0], p["a"], p["wx"], p["wy"], w, h)
        k("k_diag", n, self.q[0], w, h)
        for l in range(1, len(self.size)):
            (a, b), (c, d) = self.size[l-1], self.size[l]
            k("k_coarsen", c*d, self.q[l-1], self.q[l], a, b, self.mode)
            k("k_diag", c*d, self.q[l], c, d)
        k("k_gradient", n, x, p["P"], p["Gx"], p["Gy"], self.q[0], self.g[0], w, h)
        self.ctl.zero_()
        self.s.zero_()
        self.As.zero_()

    def step(self, x, first):
        k, w, h, n = self.k, self.w, self.h, self.w*self.h
        self.cycle(first)
        k("k_dots", n, self.e[0], self.q[0], self.g[0], self.As, self.Ad, self.part, w, h, blocks=self.blocks)
        k("k_control", 1, self.part, self.blocks, self.ctl, int(self.c.momentum), blocks=1)
        k("k_step", n, x, self.g[0], self.s, self.As, self.e[0], self.Ad, self.zold, self.q[0], self.ctl, n,
          int(self.c.method == 2 and bool(self.c.history)))

    def record(self, p, iters):
        """The whole solve as one CUDA graph, so timing excludes Python launch overhead."""
        g, x = torch.cuda.CUDAGraph(), torch.empty_like(p["P"])
        with torch.cuda.stream(self.stream):
            g.capture_begin()
            self.solve(p, iters, x)
            g.capture_end()
        return g, x

    def solve(self, p, iters, x=None):
        x = p["P"].clone() if x is None else x.copy_(p["P"])
        self.setup(p, x)
        for i in range(iters):
            self.step(x, i == 0)
        return x


def upload(p):
    return {k: torch.from_numpy(v).cuda().contiguous() for k, v in p.items()}

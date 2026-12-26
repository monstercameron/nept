"""Scenes, native bindings and shared evaluation helpers for the specular chain experiment."""
import ctypes as C
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / ".research" / "build"
K, MV, SURF, HALF = 16, 4, 3 + 64, 1.5
FLAGS = ["-std=c++20", "-O3", "-ffast-math", "-fno-finite-math-only", "-mcpu=native", "-shared"]


class Scene(C.Structure):
    _fields_ = [("k", C.c_int), ("ns", C.c_int), ("surf", C.c_int * MV), ("refl", C.c_int * MV),
                ("n", C.c_double * (MV + 1)), ("half", C.c_double)]


class Cfg(C.Structure):
    _fields_ = [(f, C.c_int) for f in
                ("solver", "constraint", "maxit", "seed", "screen", "netSteps", "netGuard", "pad")] + \
               [(f, C.c_double) for f in ("tol", "cap", "jitter", "lam0", "handover")]


class Net(C.Structure):
    _fields_ = [(f, C.c_int) for f in ("mode", "F", "W", "O", "S")] + \
               [("reach", C.c_double), ("w", C.c_void_p), ("stencil", C.c_void_p)]


def cfg(solver=0, constraint=0, maxit=20, seed=0, screen=1, net_steps=0, guard=1,
        tol=1e-5, cap=0.0, jitter=0.2, lam0=1e-2, handover=0.0):
    return Cfg(solver, constraint, maxit, seed, screen, net_steps, guard, 0, tol, cap, jitter, lam0, handover)


# name: surfaces hit in order, reflection flags, refractive index per segment, surface heights,
# macro curvature range, rms ripple slope range, receiver z range, light z range
SCENES = {
    "mirror": dict(surf=[0], refl=[1], n=[1, 1], z=[0.], c=.15, slope=(.04, .15), D=(.8, 2.), L=(1., 3.)),
    "water": dict(surf=[0], refl=[0], n=[1.33, 1], z=[0.], c=.05, slope=(.05, .18), D=(-2., -1.), L=(2., 4.)),
    "lens": dict(surf=[0, 1], refl=[0, 0], n=[1, 1.5, 1], z=[-.4, 0.], c=.3, slope=(.03, .12), D=(-2.5, -1.2), L=(1.5, 3.)),
    "pool": dict(surf=[0, 1, 0], refl=[0, 1, 0], n=[1, 1.33, 1.33, 1], z=[0., -.8], c=.05, slope=(.03, .10), D=(.8, 2.), L=(1., 3.)),
    "slabs": dict(surf=[0, 1, 2, 3], refl=[0] * 4, n=[1, 1.5, 1, 1.5, 1], z=[-.9, -.6, 0., .3], c=.15, slope=(.02, .08), D=(-2.5, -1.6), L=(1.5, 3.)),
    # Steeper versions with several to dozens of simultaneous paths (glints, folded caustics).
    "glints": dict(surf=[0], refl=[1], n=[1, 1], z=[0.], c=.1, slope=(.15, .35), wave=(.3, .9), D=(.8, 2.), L=(1., 3.)),
    "caustic": dict(surf=[0], refl=[0], n=[1.33, 1], z=[0.], c=.05, slope=(.2, .4), wave=(.3, .9), D=(-3., -1.5), L=(2., 4.)),
    "frosted": dict(surf=[0, 1], refl=[0, 0], n=[1, 1.5, 1], z=[-.5, 0.], c=.2, slope=(.12, .25), wave=(.3, .9), D=(-2.5, -1.2), L=(1.5, 3.)),
}
EASY, HARD = ("mirror", "water", "lens", "pool", "slabs"), ("glints", "caustic", "frosted")


def scene(name):
    d = SCENES[name]
    pad = lambda v, m: list(v) + [0] * (m - len(v))
    return Scene(len(d["surf"]), len(d["z"]), (C.c_int * MV)(*pad(d["surf"], MV)),
                 (C.c_int * MV)(*pad(d["refl"], MV)), (C.c_double * (MV + 1))(*pad(d["n"], MV + 1)), HALF)


def surfaces(name, count, rng, family="ripple"):
    """[count, surfaces, SURF] height fields. Families other than 'ripple' are never trained on."""
    d = SCENES[name]
    m = len(d["z"])
    s = np.zeros((count, m, SURF))
    s[..., 0] = np.array(d["z"])
    s[..., 1] = rng.uniform(-d["c"], d["c"], (count, m))
    s[..., 2] = 1
    lo, hi = d["slope"]
    ph = rng.uniform(0, 2 * np.pi, (count, m, K))
    if family == "ripple":
        lam = np.exp(rng.uniform(*np.log(d.get("wave", (.35, 1.4))), (count, m, K)))
        th = rng.uniform(0, 2 * np.pi, (count, m, K))
        w = rng.uniform(.3, 1, (count, m, K))
        slope = rng.uniform(lo, hi, (count, m, 1))
    elif family == "choppy":  # short, directional, steeper
        lam = np.exp(rng.uniform(np.log(.18), np.log(.6), (count, m, K)))
        th = rng.uniform(0, 2 * np.pi, (count, m, 1)) + rng.normal(0, .5, (count, m, K))
        w = rng.uniform(.3, 1, (count, m, K))
        slope = rng.uniform(hi, 1.4 * hi, (count, m, 1))
    elif family == "hammered":  # hexagonal dimples: three gratings at 120 degrees and overtones
        base = rng.uniform(.4, .8, (count, m, 1))
        order = np.array([1, 1, 1, 2, 2, 2] + [1] * (K - 6))
        lam = base / order * np.ones((count, m, K))
        th = rng.uniform(0, np.pi, (count, m, 1)) + np.array([0, 1, 2, 0, 1, 2] + [0] * (K - 6)) * np.pi / 3
        w = np.array([1, 1, 1, .35, .35, .35] + [0] * (K - 6)) * np.ones((count, m, K))
        slope = rng.uniform(lo, hi, (count, m, 1)) * 1.2
    else:
        raise ValueError(family)
    k = 2 * np.pi / lam
    w = w / np.sqrt((w ** 2).sum(-1, keepdims=True) / 2) * slope
    s[..., 3:3 + K], s[..., 3 + K:3 + 2 * K] = k * np.cos(th), k * np.sin(th)
    s[..., 3 + 2 * K:3 + 3 * K], s[..., 3 + 3 * K:] = ph, w / k
    return s


def endpoints(name, count, rng):
    d = SCENES[name]
    xy = rng.uniform(-1, 1, (2, count, 2))
    return (np.column_stack([xy[0], rng.uniform(*d["D"], count)]),
            np.column_stack([xy[1], rng.uniform(*d["L"], count)]))


def problems(name, geometries, per, seed, family="ripple"):
    rng = np.random.default_rng(seed)
    s = surfaces(name, geometries, rng, family)
    D, L = endpoints(name, geometries * per, rng)
    return dict(name=name, s=s, g=np.repeat(np.arange(geometries), per).astype(np.int32), D=D, L=L,
                n=geometries * per, k=len(SCENES[name]["surf"]))


_lib = None


def build(force=False):
    src, dll = HERE / "manifold.cpp", BUILD / "manifold.dll"
    if force or not dll.exists() or dll.stat().st_mtime < src.stat().st_mtime:
        BUILD.mkdir(parents=True, exist_ok=True)
        cxx = os.environ.get("CXX", r"C:\Program Files\LLVM\bin\clang++.exe")
        subprocess.run([cxx, *FLAGS, str(src), "-o", str(dll)], check=True)
    return dll


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(str(build()))
        _lib.run.restype = C.c_int64
    return _lib


def ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)


def f64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def run(p, c, tries, rng=None, net=None, given=None):
    """Solve `tries` seeds for every problem on one thread. Returns states, flags, counts, ns."""
    n, N, sc = p["n"], 2 * p["k"], scene(p["name"])
    X, ok, ct = np.zeros((n, tries, N)), np.zeros((n, tries), np.uint8), np.zeros(4, np.int64)
    rnd = None if c.seed == 3 else rng.random((n, tries, c.screen, N))
    given = None if given is None else f64(given)
    s, D, L = f64(p["s"]), f64(p["D"]), f64(p["L"])
    ns = lib().run(C.byref(sc), ptr(s), n, ptr(p["g"]), ptr(D), ptr(L), tries, C.byref(c),
                   C.byref(net) if net else None, ptr(rnd), ptr(given), ptr(X), ptr(ok), ptr(ct))
    return X, ok.astype(bool), ct, ns


def verify(p, X, ok):
    """Polish and classify converged states. Codes: 0 valid, 1 not specular, 2 wrong branch,
    3 occluded, 4 outside, 9 did not converge."""
    n, m, N = X.shape
    i, j = np.nonzero(ok)
    x = f64(X[i, j])
    code, err, w = np.zeros(len(i), np.uint8), np.zeros(len(i)), np.zeros(len(i))
    s, D, L, g = f64(p["s"]), f64(p["D"][i]), f64(p["L"][i]), np.ascontiguousarray(p["g"][i])
    lib().verify(C.byref(scene(p["name"])), ptr(s), len(i), ptr(g), ptr(D), ptr(L), ptr(x), ptr(code), ptr(err), ptr(w))
    out = np.full((n, m), 9, np.uint8)
    out[i, j] = code
    P, W, A = X.copy(), np.zeros((n, m)), np.full((n, m), np.pi)
    P[i, j], W[i, j], A[i, j] = x, w, err
    return out, P, W, A


def residual(p, X, kind=0):
    N = 2 * p["k"]
    X = f64(X)
    c, J = np.zeros((p["n"], N)), np.zeros((p["n"], N, N))
    s, D, L = f64(p["s"]), f64(p["D"]), f64(p["L"])
    lib().residual(C.byref(scene(p["name"])), ptr(s), p["n"], ptr(p["g"]), ptr(D), ptr(L), kind, ptr(X), ptr(c), ptr(J))
    return c, J


def learned(p, X, net):
    """Displacement proposed by the native network, for the parity test."""
    X, dX, (native, keep) = f64(X), np.zeros(X.shape), net.native()
    s, D, L = f64(p["s"]), f64(p["D"]), f64(p["L"])
    lib().learned(C.byref(scene(p["name"])), ptr(s), p["n"], ptr(p["g"]), ptr(D), ptr(L), C.byref(native), ptr(X), ptr(dX))
    return dX


def costs(p, X, net=None, reps=200000):
    """ns for: slope, slope and curvature, full Newton iteration, SMS-constraint iteration, network."""
    s, D, L, X, out = f64(p["s"][p["g"][0]]), f64(p["D"][0]), f64(p["L"][0]), f64(X), np.zeros(6)
    lib().microbench(C.byref(scene(p["name"])), ptr(s), ptr(D), ptr(L), C.byref(net) if net else None, ptr(X), reps, ptr(out))
    return out[:5]


class Roots:
    """Reference set of distinct verified roots per problem."""

    def __init__(self, n, tol=1e-4):
        self.x, self.w, self.tol = [[] for _ in range(n)], [[] for _ in range(n)], tol

    def add(self, code, P, W):
        for i in range(len(self.x)):
            for j in np.nonzero(code[i] == 0)[0]:
                x = P[i, j]
                if not any(np.abs(x - y).max() < self.tol for y in self.x[i]):
                    self.x[i].append(x)
                    self.w[i].append(W[i, j])

    def ids(self, code, P):
        out = np.full(code.shape, -1, np.int32)
        for i in range(len(self.x)):
            if self.x[i]:
                R = np.array(self.x[i])
                j = np.nonzero(code[i] == 0)[0]
                if len(j):
                    d = np.abs(P[i, j][:, None] - R[None]).max(-1)
                    b = d.argmin(1)
                    out[i, j] = np.where(d[np.arange(len(j)), b] < self.tol, b, -1)
        return out

    @property
    def count(self):
        return np.array([len(x) for x in self.x])


def classify(p, X, ok, cell=2e-4):
    """verify() on distinct converged states only, mapped back to every attempt."""
    n, m, N = X.shape
    i, j = np.nonzero(ok)
    code, P, W, A = np.full((n, m), 9, np.uint8), X.copy(), np.zeros((n, m)), np.full((n, m), np.pi)
    if len(i):
        key = np.column_stack([i, np.round(X[i, j] / cell).astype(np.int64)])
        _, first, back = np.unique(key, axis=0, return_index=True, return_inverse=True)
        back = back.reshape(-1)
        q = dict(p, n=len(first), g=p["g"][i[first]], D=p["D"][i[first]], L=p["L"][i[first]])
        c, x, w, a = verify(q, X[i[first], j[first]][:, None], np.ones((len(first), 1), bool))
        code[i, j], P[i, j], W[i, j], A[i, j] = c[back, 0], x[back, 0], w[back, 0], a[back, 0]
    return code, P, W, A


def reference(p, tries, seed=99):
    """Distinct verified roots pooled over solvers and seed distributions."""
    rng, R, new = np.random.default_rng(seed), Roots(p["n"]), []
    for c in (cfg(2, 0, 60), cfg(0, 0, 30), cfg(1, 0, 40, seed=1, jitter=.35), cfg(0, 0, 30, seed=2)):
        X, ok, _, _ = run(p, c, tries, rng)
        before = R.count.sum()
        code, P, W, _ = classify(p, X, ok)
        R.add(code, P, W)
        new.append(int(R.count.sum() - before))
    return R, new


class Discovery:
    """Expected share of known paths found after m independent tries, from per-path hit rates.

    A path hit in a fraction p of the tries is missing after m tries with probability (1-p)^m. This uses
    every try and does not depend on the order in which seeds happened to be drawn.
    """

    M = np.exp(np.linspace(0, np.log(1e7), 600))

    def __init__(self, ids, R, group):
        has = np.nonzero(R.count)[0]
        self.g, self.table = group[has], np.zeros((2, len(self.M), len(has)))
        for j, i in enumerate(has):
            n = R.count[i]
            p = np.bincount(ids[i][ids[i] >= 0], minlength=n)[:n] / ids.shape[1]
            w = np.minimum(R.w[i], np.median(R.w[i]) * 50)  # bright paths matter more, folds are unbounded
            w = w / w.sum() if w.sum() > 0 else np.full(n, 1 / n)
            found = 1 - (1 - p) ** self.M[:, None]
            self.table[0, :, j], self.table[1, :, j] = found.mean(1), found @ w

    def curve(self, m, bright=False):
        return float(np.interp(np.log(m), np.log(self.M), self.table[int(bright)].mean(1)))

    def tries(self, level, bright=False, pick=None):
        """Tries needed for an expected share `level`; at least one, infinite if it is never reached."""
        t = self.table[int(bright)]
        c = (t if pick is None else t[:, pick]).mean(1)
        k = int(np.searchsorted(c, level))  # c never decreases with m
        if k == 0:
            return 1.
        if k == len(c):
            return float("inf")
        a = (level - c[k - 1]) / (c[k] - c[k - 1])
        return float(np.exp(np.log(self.M[k - 1]) * (1 - a) + np.log(self.M[k]) * a))

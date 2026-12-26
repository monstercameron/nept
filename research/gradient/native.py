"""Builds and wraps the C++ tracer and solvers (cpu.cpp). All arrays are float32."""
import ctypes as C
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]/".research"/"gradient"
F3 = C.c_float*3


class Box(C.Structure):
    _fields_ = [("lo", F3), ("hi", F3), ("rgb", F3), ("check", C.c_float)]


class Ball(C.Structure):
    _fields_ = [("c", F3), ("r", C.c_float), ("rgb", F3), ("check", C.c_float)]


class Lamp(C.Structure):
    _fields_ = [("x", C.c_float), ("z", C.c_float), ("sx", C.c_float), ("sz", C.c_float),
                ("rgb", F3), ("pad", C.c_float)]


class Scene(C.Structure):
    _fields_ = [("nbox", C.c_int), ("nball", C.c_int), ("nlamp", C.c_int), ("depth", C.c_int),
                ("wall", F3*6), ("check", C.c_float*6),
                ("eye", F3), ("right", F3), ("up", F3), ("fwd", F3),
                ("lamp", Lamp*2), ("box", Box*16), ("ball", Ball*4)]


class Config(C.Structure):
    _fields_ = [(k, C.c_int) for k in
                ("method", "pre", "post", "coarse", "min_size", "history", "momentum")] + \
               [("mix", C.c_float), ("scale", C.c_float)]


def config(method="mg", pre=0, post=1, coarse=24, min_size=2048, history=1, momentum=1, mix=0., scale=.7):
    return Config(dict(jacobi=0, mg=1, net=2)[method], pre, post, coarse, min_size, history, momentum, mix, scale)


def build():
    out = WORK/"build"/"gradient.dll"
    src = [HERE/f for f in ("cpu.cpp", "trace.h", "solve.h", "common.h", "native.py")]
    if out.exists() and out.stat().st_mtime > max(f.stat().st_mtime for f in src):
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    clang = os.environ.get("CLANGXX") or shutil.which("clang++") or r"C:\Program Files\LLVM\bin\clang++.exe"
    omp = Path(clang).resolve().parents[1]/"lib"/"libomp.lib"      # LLVM's own runtime, not the MSVC one
    subprocess.run([clang, "-O3", "-ffast-math", "-fno-finite-math-only", "-mcpu=native", "-std=c++17",
                    "-fopenmp", "-shared", "-o", str(out), str(HERE/"cpu.cpp")]+([str(omp)] if omp.exists() else []), check=True)
    return out


def load():
    path = build()
    for d in (Path(r"C:\Program Files\LLVM\bin"),):
        if d.exists():
            os.add_dll_directory(str(d))
    lib = C.CDLL(str(path))
    lib.solve.restype = lib.gap.restype = C.c_double
    assert lib.scene_bytes() == C.sizeof(Scene)
    lib.set_threads(int(os.environ.get("GRADIENT_THREADS", 3)))
    return lib


lib = load()
NET_SIZE = lib.net_size()
TALLY = 20   # f(3) f2 d[4](12) d2[4]


def ptr(a):
    if a is None:
        return None
    assert a.flags.c_contiguous and a.dtype in (np.float32, np.float64)
    return a.ctypes.data_as(C.c_void_p)


def gbuffer(scene, w, h):
    out = [np.zeros((h, w, 3), np.float32) for _ in range(4)]
    lib.gbuffer(C.byref(scene), w, h, *map(ptr, out))
    return out


def sample(scene, pos, nrm, spp, seed, gradients, first=0):
    h, w = pos.shape[:2]
    t = np.zeros((h, w, TALLY), np.float32)
    lib.sample(C.byref(scene), w, h, ptr(pos), ptr(nrm), first, spp, C.c_uint(seed), int(gradients), ptr(t))
    return t


def solve(prob, x0, iters, cfg, net=None, trace=False):
    """Returns x, or a dict with every iterate and its energy when trace is set."""
    h, w = x0.shape[:2]
    x = np.ascontiguousarray(x0, np.float32).copy()
    trail = np.zeros((iters, h, w, 3), np.float32) if trace else None
    en = np.zeros(iters+1) if trace else None
    setup = C.c_double()
    ms = lib.solve(w, h, *(ptr(prob[k]) for k in ("P", "Gx", "Gy", "a", "wx", "wy")), ptr(x), iters,
                   C.byref(cfg), ptr(net), ptr(trail), ptr(en), C.byref(setup))
    return dict(x=x, trail=trail, energy=en, ms=ms, setup_ms=setup.value)


def gap(prob, x, y):
    h, w = x.shape[:2]
    return lib.gap(w, h, ptr(np.ascontiguousarray(x)), ptr(y), *(ptr(prob[k]) for k in ("a", "wx", "wy")))


def gradient64(prob, x):
    """Energy gradient in double precision, written straight from the energy."""
    p = {k: prob[k].astype(np.float64) for k in ("P", "Gx", "Gy", "a", "wx", "wy")}
    g = p["a"][..., None]*(x-p["P"])
    ex = p["wx"][:, :-1, None]*(x[:, 1:]-x[:, :-1]-p["Gx"][:, :-1])
    ey = p["wy"][:-1, :, None]*(x[1:]-x[:-1]-p["Gy"][:-1])
    g[:, :-1] -= ex
    g[:, 1:] += ex
    g[:-1] -= ey
    g[1:] += ey
    return g


def minimizer(prob, rounds=5):
    """Converged solution by iterative refinement.

    Each round solves for a float32 correction e of the double precision
    gradient g: with P = -g/a and zero differences, the energy of e is
    1/2 e'Ae + g'e, up to a constant.
    """
    x, zero = prob["P"].astype(np.float64), np.zeros_like(prob["P"])
    for _ in range(rounds):
        g = gradient64(prob, x)
        fix = dict(prob, P=np.ascontiguousarray(-g/prob["a"][..., None], np.float32), Gx=zero, Gy=zero)
        x += solve(fix, zero, 25, config(pre=1, post=1))["x"]
    return x.astype(np.float32)

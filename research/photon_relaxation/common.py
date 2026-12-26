"""Scenes, seed sets, native bindings and metrics for the photon relaxation study."""
import ctypes as C
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / ".research" / "photon"
WAVES, MARGIN, ETA = 8, .35, 1 / 1.33
P, CROP, BLOCK = 160, 16, 8  # image size, unscored border, side of a flux block
FLAGS = ["-std=c++20", "-O3", "-ffast-math", "-fno-finite-math-only", "-mcpu=native", "-shared"]

# Three disjoint seed sets. CONFIRM stays untouched until every method and parameter is final.
TUNE = [("waves", s) for s in (0, 1)]
GATE = [(k, s) for k in ("waves", "cross", "fast", "step", "rough") for s in (100, 101, 102)]
CONFIRM = [(k, s) for k in ("waves", "cross", "fast", "step", "rough", "deep") for s in (200, 201, 202, 203)]


class Scene(C.Structure):
    _fields_ = [("waves", C.c_int), ("pad", C.c_int)] + [(f, C.c_double * WAVES) for f in ("kx", "ky", "om", "ph", "a")] + \
               [(f, C.c_double) for f in ("depth", "depth2", "edge", "rough", "eta")]


class Config(C.Structure):
    _fields_ = [(f, C.c_int) for f in ("n", "emission", "guard", "iters", "rebuild", "neighbours", "splat", "seed")] + \
               [(f, C.c_double) for f in ("alpha", "scale", "px", "guard_hi", "cap", "keep", "ema")]


class Stats(C.Structure):
    _fields_ = [(f, C.c_double) for f in ("trace", "relax", "splat", "landed", "moved", "outside", "carried")]


DEFAULT = dict(n=20000, emission=0, guard=0, iters=0, rebuild=1, neighbours=6, splat=0, seed=7,
               alpha=1., scale=1., px=1., guard_hi=.2, cap=1., keep=0., ema=1.)


def config(**kw):
    assert set(kw) <= set(DEFAULT), kw
    return Config(**(DEFAULT | kw))


def make_scene(kind, seed, focus=None):
    """Random travelling waves. `focus` is the RMS surface curvature in units of the curvature that focuses on the floor."""
    rng = np.random.default_rng([seed, sorted(("waves", "cross", "fast", "step", "rough", "deep", "fold")).index(kind)])
    if kind == "fold":  # one straight wave along x, for tests
        cycles, angle, w = np.array([3.]), np.zeros(1), np.ones(1)
    elif kind == "cross":  # two strong wave trains with crossing crests, plus weak ripples
        base = rng.uniform(0, 2 * np.pi)
        cycles = np.r_[rng.uniform(2.5, 3.5, 2), rng.uniform(4, 6, 2)]
        angle = np.r_[base, base + rng.uniform(1., 2.1), rng.uniform(0, 2 * np.pi, 2)]
        w = np.array([1., 1., .2, .2])
    else:
        cycles, angle, w = rng.uniform(2, 5, 6), rng.uniform(0, 2 * np.pi, 6), rng.uniform(.5, 1, 6)
    k = 2 * np.pi * cycles
    focus = focus or {"cross": 1.5, "deep": 2.4, "fold": 1.5}.get(kind, 1.3)
    curve = w * focus / np.sqrt((w**2).sum() / 2) / (1 - ETA)
    s, n = Scene(waves=len(k), depth=1., depth2=.7, edge=.5 if kind == "step" else 2., eta=ETA,
                 rough=.01 if kind == "rough" else 0.), len(k)
    s.kx[:n], s.ky[:n], s.a[:n] = k * np.cos(angle), k * np.sin(angle), curve / k**2
    s.om[:n] = (.6 if kind == "fast" else .15) * np.sqrt(cycles / 3)  # radians per frame, deep-water dispersion
    s.ph[:n] = rng.uniform(0, 2 * np.pi, n)
    return s


_lib = None


def build(force=False):
    src, dll = HERE / "photon.cpp", ROOT / ".research" / "build" / "photon.dll"
    if force or not dll.exists() or dll.stat().st_mtime < src.stat().st_mtime:
        dll.parent.mkdir(parents=True, exist_ok=True)
        cxx = os.environ.get("CXX", r"C:\Program Files\LLVM\bin\clang++.exe")
        subprocess.run([cxx, *FLAGS, str(src), "-o", str(dll)], check=True)
    return dll


def lib():
    global _lib
    if _lib is None:
        _lib = C.CDLL(str(build()))
        d, i, p = C.c_double, C.c_int, C.c_void_p
        _lib.frame.argtypes = [p, p, d, i, i, p, p, p, p, p, p]
        _lib.reference.argtypes = [p, d, i, d, i, p]
        _lib.landings.argtypes = [p, d, i, p, p]
        _lib.neighbours.argtypes = [i, p, p, i, p, p]
        for f in (_lib.frame, _lib.reference, _lib.landings, _lib.neighbours):
            f.restype = None
    return _lib


def ptr(a):
    return None if a is None else a.ctypes.data_as(C.c_void_p)


class Sequence:
    """Renders consecutive frames of one arm and keeps the state it carries."""

    def __init__(self, scene, cfg):
        self.scene, self.cfg, self.index = scene, cfg, 0
        self.shift, self.on = np.zeros((cfg.n, 2)), np.zeros(cfg.n, np.int8)
        self.last = np.zeros((P, P))

    def step(self, points=False):
        img, st = np.empty((P, P)), Stats()
        pts = np.empty((self.cfg.n, 5)) if points else None
        lib().frame(C.byref(self.scene), C.byref(self.cfg), float(self.index), self.index, P, ptr(self.shift), ptr(self.on),
                    ptr(self.last), ptr(img), C.byref(st), ptr(pts))
        self.index += 1
        return (img, st, pts) if points else (img, st)


def reference(scene, t, m=2560, shift=.5):
    img = np.empty((P, P))
    lib().reference(C.byref(scene), float(t), m, shift, P, ptr(img))
    return img


def landings(scene, t, uv):
    uv = np.ascontiguousarray(uv, np.float64)
    out = np.empty((len(uv), 7))
    lib().landings(C.byref(scene), float(t), len(uv), ptr(uv), ptr(out))
    return out


# Metrics

def bilinear(img, y, x):
    y, x = np.clip(y, 0, P - 1.001), np.clip(x, 0, P - 1.001)
    i, j = y.astype(int), x.astype(int)
    f, g = y - i, x - j
    return (1 - f) * ((1 - g) * img[i, j] + g * img[i, j + 1]) + f * ((1 - g) * img[i + 1, j] + g * img[i + 1, j + 1])


OFFSETS = np.arange(-5, 5.01, .25)


class Folds:
    """Bright ridges of a reference image and the lines across them. Positive offsets point to the brighter side."""

    def __init__(self, ref, edge_column=None):
        a = np.pad(ref, 1, mode="edge")
        s = sum(w * v * a[1 + i:P + 1 + i, 1 + j:P + 1 + j] for i, w in ((-1, .25), (0, .5), (1, .25))
                for j, v in ((-1, .25), (0, .5), (1, .25)))
        gy, gx = np.gradient(s)
        hyy, hxy = np.gradient(gy)
        hxx = np.gradient(gx, axis=1)
        th = .5 * np.arctan2(2 * hxy, hxx - hyy)  # axis of the larger eigenvalue
        low = .5 * (hxx + hyy) - np.hypot(.5 * (hxx - hyy), hxy)
        nx, ny = -np.sin(th), np.cos(th)  # axis of the most negative curvature: across the ridge
        yy, xx = np.mgrid[0:P, 0:P].astype(float)
        keep = (s > 2.5 * ref.mean()) & (low < 0) & (s >= bilinear(s, yy + ny, xx + nx)) & (s >= bilinear(s, yy - ny, xx - nx))
        keep[:CROP] = keep[-CROP:] = keep[:, :CROP] = keep[:, -CROP:] = False
        if edge_column is not None:  # lines must not cross the surface boundary
            keep[:, max(0, edge_column - 6):edge_column + 6] = False
        y, x = np.nonzero(keep)
        ny, nx = ny[y, x], nx[y, x]
        line = bilinear(ref, y[:, None] + ny[:, None] * OFFSETS, x[:, None] + nx[:, None] * OFFSETS)
        side = np.where(line[:, OFFSETS > 1].sum(1) >= line[:, OFFSETS < -1].sum(1), 1., -1.)
        self.y, self.x = y[:, None] + (ny * side)[:, None] * OFFSETS, x[:, None] + (nx * side)[:, None] * OFFSETS
        self.line = self.sample(ref)
        self.peak = self.locate(self.line)

    def sample(self, img):
        return bilinear(img, self.y, self.x)

    @staticmethod
    def locate(line):
        near = np.abs(OFFSETS) <= 3
        return OFFSETS[near][np.argmax(line[:, near], 1)]

    def measure(self, img):
        if len(self.y) < 10:
            return dict(sharpness=np.nan, peak_abs=np.nan, peak_signed=np.nan)
        line = self.sample(img)
        d, r = np.diff(line, axis=1), np.diff(self.line, axis=1)
        off = self.locate(line) - self.peak
        return dict(sharpness=float((d * r).sum() / (r * r).sum()), peak_abs=float(np.abs(off).mean()), peak_signed=float(off.mean()))


def crop(img):
    return img[CROP:-CROP, CROP:-CROP]


def blocks(img):
    c = crop(img)
    n = c.shape[0] // BLOCK
    return c.reshape(n, BLOCK, n, BLOCK).mean((1, 3))


def errors(img, ref):
    a, r = crop(img), crop(ref)
    m = r.mean()
    return dict(smape=float(np.mean(2 * np.abs(a - r) / (a + r + .01 * m))), nrmse=float(np.sqrt(np.mean((a - r)**2)) / m),
                flux=float(np.abs(blocks(img) - blocks(ref)).mean() / m), total=float(a.mean() / m - 1))


def temporal(img, before, ref, ref_before):
    """Error of the change between two frames, so correct motion is not punished."""
    return float(np.sqrt(np.mean(crop((img - before) - (ref - ref_before))**2)) / crop(ref).mean())

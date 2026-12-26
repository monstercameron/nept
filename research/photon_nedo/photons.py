"""Photon problems, relaxation energy and update rules. The tracer, splatting and metrics come from the photon baseline."""
import importlib.util
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import nedo

HERE = Path(__file__).resolve().parent
BASELINE = "cb62602"  # commit on research/opus-manifold; read from git, never from the other worktree
N, FRAME, K, EDGE = 8000, 3, 6, .05  # emitted photons, frame, neighbours, width of the pinned border


def _load():
    folder = HERE / ".research" / "baseline"  # the baseline then builds into HERE/.research, which git ignores
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("common.py", "photon.cpp"):
        blob = subprocess.run(["git", "show", f"{BASELINE}:research/photon_relaxation/{name}"], cwd=HERE,
                              capture_output=True, check=True).stdout
        if not (folder / name).exists() or (folder / name).read_bytes() != blob:
            (folder / name).write_bytes(blob)
    spec = importlib.util.spec_from_file_location("photon_baseline", folder / "common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


base = _load()
W = 1 + 2 * base.MARGIN


@dataclass
class Problem:
    """Landing points stay fixed in `home`. Only the displacement along the surface is optimised."""
    home: np.ndarray     # n x 2, in tangent coordinates of the flat receiver
    J: np.ndarray        # n x 2 x 2, landing by emission
    sheet: np.ndarray    # photons interact only within one label (surface and orientation of J)
    spacing: float       # emission spacing
    pinned: np.ndarray
    lo: tuple = (0., 0.)
    hi: tuple = (1., 1.)
    scene: object = None
    ids: np.ndarray = None    # index among the emitted photons
    patch: np.ndarray = None  # surface

    def __post_init__(self):
        n = len(self.home)
        self.home, sheet = np.ascontiguousarray(self.home, np.float64), np.ascontiguousarray(self.sheet, np.int32)
        ids, d2 = np.empty((n, K), np.int32), np.empty((n, K))
        base.lib().neighbours(n, base.ptr(self.home), base.ptr(sheet), K, base.ptr(ids), base.ptr(d2))
        self.radius = np.sqrt(np.where(ids >= 0, d2, 0).max(1))
        alone = self.radius <= 0
        self.radius[alone], self.pinned = self.spacing, self.pinned | alone
        i, j = np.repeat(np.arange(n), K), ids.ravel()
        i, j = i[j >= 0], j[j >= 0]
        pairs = np.unique(np.minimum(i, j).astype(np.int64) * n + np.maximum(i, j))
        self.a, self.b = pairs // n, pairs % n  # undirected, fixed for the whole solve
        self.reach = .5 * (self.radius[self.a] + self.radius[self.b])
        me = np.arange(n)
        src, dst = np.r_[self.b, self.a, me], np.r_[self.a, self.b, me]
        self.nbr = src[np.argsort(dst, kind="stable")]
        self.ptr = np.r_[0, np.cumsum(np.bincount(dst, minlength=n))]
        self.U, self.S, _ = np.linalg.svd(self.J)


def offset(b, seed=7):
    """Hash of photon.cpp for the start of the fixed emission pattern."""
    M = 2**64 - 1
    x = (seed * 2 + b + 0x9E3779B97F4A7C15) & M
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & M
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & M
    return ((x ^ (x >> 31)) >> 11) * 2.**-53


def pattern(n):
    i = np.arange(1, n + 1)
    return np.c_[np.modf(i * .7548776662466927 + offset(1))[0], np.modf(i * .5698402909980532 + offset(2))[0]]


def water(kind, seed, n=N):
    scene = base.make_scene(kind, seed)
    out = base.landings(scene, FRAME, pattern(n) * W - base.MARGIN)
    ids = np.flatnonzero((out[:, 2] >= 0) & ((out[:, :2] >= 0) & (out[:, :2] <= 1)).all(1))
    home, patch, J = out[ids, :2], out[ids, 2].astype(np.int32), out[ids, 3:].reshape(-1, 2, 2)
    return Problem(home, J, 2 * patch + (np.linalg.det(J) > 0), W / np.sqrt(n), ((home < EDGE) | (home > 1 - EDGE)).any(1),
                   scene=scene, ids=ids, patch=patch)


def known(name, random, n=2000):
    """Light with a known answer. The mass left of x is x for `uniform` and sqrt(x) for `square` and `fold`.

    x = 0 is a real bright edge in `square` and `fold`, so nothing stops photons from leaking past it.
    """
    e = np.random.default_rng(5).random((n, 2)) if random else pattern(n)
    u = 2 * e[:, 0] - 1 if name == "fold" else e[:, 0]
    home = np.c_[u if name == "uniform" else u * u, e[:, 1]]
    J = np.zeros((n, 2, 2))
    J[:, 0, 0], J[:, 1, 1] = 1 if name == "uniform" else 2 * u, 1
    pinned = (home > 1 - EDGE).any(1) | (home[:, 1] < EDGE) | ((home[:, 0] < EDGE) & (name == "uniform"))
    return Problem(home, J, (u > 0).astype(np.int32), np.sqrt((2 if name == "fold" else 1) / n), pinned,
                   lo=(0. if name == "uniform" else -1., 0.))


def mass_errors(name, points, before):
    exact = lambda x: x if name == "uniform" else np.sqrt(x)
    left = lambda p, x: float((p[:, 0] < x).mean())
    edges = np.linspace(0, 1, 9)
    want = np.diff(exact(edges))[:, None] / 8
    bins = lambda p: float(np.sqrt(np.mean((np.histogram2d(*p.T, (edges, edges))[0] / len(p) - want)**2)) * 64)
    return dict(drift={str(x): left(points, x) - left(before, x) for x in (.04, .25, .5)},
                error_at_quarter=left(points, .25) - float(exact(.25)), leaked=left(points, 0.),
                bins=bins(points), bins_still=bins(before))


def energy(p, shift):
    """Sum over neighbour pairs of (1 - distance / reach)^2 / 2 inside the reach, and its gradient."""
    d = (p.home + shift)[p.a] - (p.home + shift)[p.b]
    dist = np.sqrt((d * d).sum(1))
    gap = np.maximum(1 - dist / p.reach, 0)
    pull = -(gap / p.reach / (dist + 1e-12))[:, None] * d
    n = len(p.home)
    g = np.stack([np.bincount(p.a, pull[:, k], n) - np.bincount(p.b, pull[:, k], n) for k in (0, 1)], 1)
    g[p.pinned] = 0
    return .5 * float((gap * gap).sum()), g


def project(p, shift, cap):
    """Limits displacement to `cap` footprints along each footprint axis, as the baseline does. None: no limit."""
    if cap is not None:
        limit = cap * p.spacing * p.S
        shift = np.einsum("nij,nj->ni", p.U, np.clip(np.einsum("nji,nj->ni", p.U, shift), -limit, limit))
    shift = np.clip(p.home + shift, p.lo, p.hi) - p.home
    return np.where(p.pinned[:, None], 0, shift)


class Classic:
    """The baseline's repulsion step with fixed neighbours and radii, plus optional momentum."""

    def __init__(self, alpha, beta=0.):
        self.alpha, self.beta = alpha, beta

    def start(self, p):
        self.gain = (self.alpha * p.radius**2 / np.maximum(np.diff(p.ptr) - 1, 1))[:, None]
        self.last = 0.

    def __call__(self, g):
        return self.beta * self.last - self.gain * g

    def accept(self, moved):
        self.last = moved


FLOOR = np.array([[1., 0.], [0., 0.], [0., 1.]])  # tangent axes in cloth space: x and z, with y up


class Learned:
    """Frozen cloth network. rho: length in cloth metres that stands for a photon's neighbour radius."""

    def __init__(self, net, rho, basis=FLOOR, odd=True, descent=True, direction=True, graph=True):
        self.net, self.rho, self.basis = net, rho, basis
        self.odd, self.descent, self.direction, self.graph = odd, descent, direction, graph

    def start(self, p):  # history never survives a change of neighbours: one graph per solve
        n = len(p.home)
        self.pinned, self.scale = p.pinned, (p.radius / self.rho)[:, None]
        self.log = np.full(3, nedo.LOG_START, np.float32)
        self.last_g = self.last_u = np.zeros((n, 3), np.float32)
        self.rows = (p.nbr, p.ptr) if self.graph else (np.arange(n), np.arange(n + 1))
        self.trace = []

    def __call__(self, g):
        g = g * self.scale  # chain rule for x = x_cloth * scale
        g3 = (g @ self.basis.T).astype(np.float32)
        inv = 1 / nedo.free_rms(g3, self.pinned)
        x = nedo.soft_clip(np.hstack([g3 * inv, self.last_g * inv, self.last_u / np.maximum(np.exp(self.log), nedo.TINY)]))
        d, change = self.net(x, *self.rows)
        if self.odd:  # average over a half turn; removes the push the network gives when there is no force
            e, other = self.net(-x, *self.rows)
            d, change = .5 * (d - e), .5 * (change + other)
        self.log = np.clip(self.log + change, nedo.LOG_MIN, nedo.LOG_MAX).astype(np.float32)
        if not self.direction:
            d = np.tanh(-g3 * inv)
        u = np.exp(self.log) * d
        u *= np.minimum(1, nedo.MAX_STEP / np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-20))
        flat = u @ self.basis  # drops the part along the surface normal
        uphill = (flat * g).sum(1) >= 0
        free = ~self.pinned
        size = lambda v: float(np.sqrt((v[free].astype(np.float64)**2).sum(1).mean())) + 1e-30
        self.trace.append(dict(log=self.log.tolist(), uphill=float(uphill[free].mean()),
                               off_plane=size(u - flat @ self.basis.T) / size(u),
                               common_drift=float(np.linalg.norm(flat[free].mean(0))) / size(flat)))
        if self.descent:
            flat = np.where(uphill[:, None], 0, flat)
        self.last_g = g3
        return flat * self.scale

    def accept(self, moved):  # like the shader: the update after projection
        self.last_u = ((moved / self.scale) @ self.basis.T).astype(np.float32)


def solve(p, step, marks, cap=1.):
    """Displacement and remaining share of the energy after each marked iteration."""
    shift, out = np.zeros_like(p.home), {}
    start, g = energy(p, shift)
    step.start(p)
    for t in range(1, max(marks) + 1):
        new = project(p, shift + step(g), cap)
        step.accept(new - shift)
        shift = new
        e, g = energy(p, shift)
        if t in marks:
            out[t] = shift, e / max(start, 1e-30)
    return out


def image(p, shift, kernel):
    """Splats the moved photons with the unchanged baseline: carry the displacement in, then relax with step size zero."""
    c = base.config(n=N, emission=0, guard=0, iters=1, alpha=0., keep=1., ema=1., **kernel)
    q = base.Sequence(p.scene, c)
    q.index = FRAME
    q.shift[p.ids], q.on[p.ids] = shift, 1 + p.patch
    img, st, pts = q.step(points=True)
    if st.landed != len(p.ids) or st.carried != len(p.ids) or np.abs(pts[p.ids, :2] - p.home - shift).max() > 1e-9:
        raise RuntimeError("The baseline did not splat the given photons")
    if abs(img.sum() / (len(p.ids) * W * W / N * base.P**2) - 1) > 1e-9:
        raise RuntimeError("Flux was created or lost")
    return img

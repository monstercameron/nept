"""Sliding-lattice methods for slide2d-v1. Causal unless marked privileged.

One frame of every sliding method:
  1. draw the previous frame's own reconstruction on a coarse monitor grid,
  2. optionally shift it by the motion seen between the last two frames,
  3. take a fixed number of spring steps toward steep areas,
  4. query light once at each vertex: 2,304 queries, no pilots, nothing stale.
Vertices keep their neighbours. The guard rejects flips and over-stretched cells.
"""
from dataclasses import dataclass

import numpy as np

import bench

MONITOR = 96     # cells across the monitor grid: two per lattice cell


# ---------------------------------------------------------------- guard

MIN_WIDTH = 0.04 * bench.CELL   # smallest allowed triangle height
MAX_EDGE = 4.0 * bench.CELL     # coverage: longest allowed triangle edge


def triangle_limits(xy, tri):
    p = xy[tri]
    edge = np.sqrt(((p - np.roll(p, -1, 1)) ** 2).sum(2)).max(1)
    # A triangle collapsed to one point has no edge; its width must read as zero.
    return 2 * bench.signed_areas(xy, tri) / np.maximum(edge, 1e-300), edge


def guard(x, move, tri, halvings=6, passes=60):
    """Shorten moves until every triangle keeps its sign, width and edge limit.

    x is valid on entry. Only the corners of offending triangles are shortened.
    After `halvings` tries they are frozen, so the frozen set can only grow; a
    triangle with three frozen corners equals its valid start.
    """
    n = len(x)
    if not np.isfinite(move).all():
        return x.copy(), np.zeros((n, n))
    scale = np.ones((n, n))
    flat = scale.reshape(-1)
    for k in range(passes):
        y = np.clip(x + scale[..., None] * move, 0.0, 1.0)
        width, edge = triangle_limits(y.reshape(-1, 2), tri)
        bad = (width < MIN_WIDTH) | (edge > MAX_EDGE)
        if not bad.any():
            return y, scale
        corners = np.unique(tri[bad])
        flat[corners] = flat[corners] * 0.5 if k < halvings else 0.0
    return x.copy(), np.zeros((n, n))


# ---------------------------------------------------------------- monitor

def blur(image, passes):
    for _ in range(passes):
        p = np.pad(image, 1, mode="edge")
        p = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        image = 0.25 * p[:, :-2] + 0.5 * p[:, 1:-1] + 0.25 * p[:, 2:]
    return image


def steepness(image):
    """Light change across one nominal lattice cell, limited to 1."""
    p = np.pad(image, 1, mode="edge")
    dx = p[1:-1, 2:] - p[1:-1, :-2]
    dy = p[2:, 1:-1] - p[:-2, 1:-1]
    return np.minimum(np.hypot(dx, dy), 1.0)


def sample_grid(grid, xy, outside=None):
    """Bilinear lookup on pixel centers. Clamps, or returns `outside` off the grid."""
    n = len(grid)
    q = xy * n - 0.5
    c = np.clip(q, 0, n - 1.000001)
    i = c.astype(np.int64)
    f = c - i
    x, y, fx, fy = i[..., 0], i[..., 1], f[..., 0], f[..., 1]
    value = ((1 - fy) * ((1 - fx) * grid[y, x] + fx * grid[y, x + 1])
             + fy * ((1 - fx) * grid[y + 1, x] + fx * grid[y + 1, x + 1]))
    if outside is not None:
        value = np.where(((q < -0.5) | (q > n - 0.5)).any(-1), outside, value)
    return value


def shift_between(old, new, limit=6):
    """Whole-image motion in grid cells from `old` to `new`, zero if unconvincing."""
    n = len(old)
    size = 2 * n
    a, b = np.fft.rfft2(old, (size, size)), np.fft.rfft2(new, (size, size))
    corr = np.fft.irfft2(b * np.conj(a), (size, size))
    k = np.arange(-limit - 1, limit + 2)
    window = corr[np.ix_(k, k)]
    inner = window[1:-1, 1:-1]
    r, c = np.unravel_index(int(np.argmax(inner)), inner.shape)
    peak = inner[r, c]
    energy = np.sqrt((old ** 2).sum() * (new ** 2).sum())
    if energy < 1e-6 or peak < 0.7 * energy:
        return np.zeros(2)
    r, c = r + 1, c + 1

    def refine(low, mid, high):
        bend = low - 2 * mid + high
        return 0.0 if bend >= -1e-12 else float(np.clip(0.5 * (low - high) / bend, -0.5, 0.5))

    return np.array((k[c] + refine(window[r, c - 1], peak, window[r, c + 1]),
                     k[r] + refine(window[r - 1, c], peak, window[r + 1, c])))


# ---------------------------------------------------------------- springs

def spring_weights(monitor, x):
    """Stiffness at the midpoint of each horizontal and vertical edge."""
    return (sample_grid(monitor, 0.5 * (x[:, 1:] + x[:, :-1])),
            sample_grid(monitor, 0.5 * (x[1:] + x[:-1])))


def spring_force(x, wh, wv):
    h = wh[..., None] * (x[:, 1:] - x[:, :-1])
    v = wv[..., None] * (x[1:] - x[:-1])
    f = np.zeros_like(x)
    f[:, :-1] += h
    f[:, 1:] -= h
    f[:-1] += v
    f[1:] -= v
    # Border points slide along their side; corners stay put.
    f[:, (0, -1), 0] = 0
    f[(0, -1), :, 1] = 0
    return f


def spring_energy(x, wh, wv):
    return 0.5 * float((wh * ((x[:, 1:] - x[:, :-1]) ** 2).sum(2)).sum()
                       + (wv * ((x[1:] - x[:-1]) ** 2).sum(2)).sum())


class Springs:
    """Frozen-weight spring matrix for a move, split into x and y parts.

    Arrays have a leading axis of 2 because x and y are pinned on different sides.
    `ground` holds stiffness to pinned points. Coarser levels merge 2 x 2 points.
    """

    def __init__(self, wh, wv, ground, free=None):
        self.wh, self.wv, self.ground, self.free = wh, wv, ground, free
        d = ground.copy()
        d[..., :-1] += wh
        d[..., 1:] += wh
        d[..., :-1, :] += wv
        d[..., 1:, :] += wv
        self.diagonal = d
        self.inverse = np.divide(1.0, d, out=np.zeros_like(d), where=d > 0)

    @classmethod
    def finest(cls, wh, wv):
        n = len(wh)
        free = np.ones((2, n, n), bool)
        free[0][:, (0, -1)] = False
        free[1][(0, -1), :] = False
        ground = np.zeros((2, n, n))
        left, right = free[..., :-1], free[..., 1:]
        ground[..., :-1] += wh * (left & ~right)
        ground[..., 1:] += wh * (right & ~left)
        low, high = free[:, :-1], free[:, 1:]
        ground[:, :-1] += wv * (low & ~high)
        ground[:, 1:] += wv * (high & ~low)
        return cls(wh * (left & right), wv * (low & high), ground, free)

    def apply(self, d):
        out = self.ground * d
        h = self.wh * (d[..., 1:] - d[..., :-1])
        v = self.wv * (d[:, 1:] - d[:, :-1])
        out[..., :-1] -= h
        out[..., 1:] += h
        out[:, :-1] -= v
        out[:, 1:] += v
        return out

    def coarser(self):
        n = self.ground.shape[1] // 2
        wh = self.wh[..., 1::2].reshape(2, n, 2, n - 1).sum(2)
        wv = self.wv[:, 1::2].reshape(2, n - 1, n, 2).sum(3)
        ground = self.ground.reshape(2, n, 2, n, 2).sum((2, 4))
        return Springs(wh, wv, ground)

    def dense_inverse(self):
        n = self.ground.shape[1]
        basis = np.eye(n * n).reshape(n * n, 1, n, n)
        columns = [self.apply(np.repeat(b, 2, 0)).reshape(2, -1) for b in basis]
        return np.linalg.inv(np.stack(columns, 2))


class Multiscale:
    """Symmetric V-cycle: smooth, correct from 2 x 2 groups, smooth."""

    def __init__(self, finest, omega=0.7):
        self.omega = omega
        self.levels = [finest]
        while self.levels[-1].ground.shape[1] % 2 == 0 and self.levels[-1].ground.shape[1] > 4:
            self.levels.append(self.levels[-1].coarser())
        self.bottom = self.levels[-1].dense_inverse()

    def __call__(self, r, level=0):
        a = self.levels[level]
        n = r.shape[1]
        if level == len(self.levels) - 1:
            return (self.bottom @ r.reshape(2, -1, 1)).reshape(r.shape)
        e = self.omega * a.inverse * r
        rest = (r - a.apply(e)).reshape(2, n // 2, 2, n // 2, 2).sum((2, 4))
        up = self(rest, level + 1).repeat(2, 1).repeat(2, 2)
        e = e + (up if a.free is None else up * a.free)
        return e + self.omega * a.inverse * (r - a.apply(e))


# ---------------------------------------------------------------- methods

@dataclass(frozen=True)
class Settings:
    steps: int
    solver: str = "plain"      # plain | multiscale | jacobi_cg
    contrast: float = 8.0      # stiffest / softest spring; sets the crowding
    blur: int = 3              # smoothing passes on the monitor grid
    momentum: float = 0.8      # plain solver only
    predict: bool = False
    hedge: float = 0.0         # share of the unshifted monitor kept when predicting
    current: bool = False      # privileged diagnostic: monitor from current light
    side: int = bench.SIDE


class Fixed:
    privileged = False

    def __init__(self, side=bench.SIDE, name=None):
        self.side = side
        self.name = name or ("fixed" if side == bench.SIDE else f"fixed_{side}")

    def reset(self, info):
        self.xy = bench.lattice(self.side).reshape(-1, 2)
        self.tri = bench.lattice_triangles(self.side)

    def step(self, frame, meter):
        return bench.Frame(self.xy, self.tri, meter.query(self.xy), np.zeros(len(self.xy), int))


def relax(x, tri, monitor, settings, trace=None):
    """Take settings.steps spring steps. One step = one force evaluation.

    `trace(step, x, wh, wv, force)` is for the energy audit and sees every state.
    """
    momentum = np.zeros_like(x)
    direction = old_force = old_z = None
    cut = 0
    for k in range(settings.steps):
        wh, wv = spring_weights(monitor, x)
        force = spring_force(x, wh, wv)
        if trace:
            trace(k, x, wh, wv, force)
        if settings.solver == "plain":
            total = np.zeros(x.shape[:2])
            total[:, :-1] += wh
            total[:, 1:] += wh
            total[:-1] += wv
            total[1:] += wv
            move = 0.8 * force / total[..., None] + settings.momentum * momentum
        else:
            springs = Springs.finest(wh, wv)
            f = np.moveaxis(force, 2, 0)
            z = Multiscale(springs)(f) if settings.solver == "multiscale" else springs.inverse * f
            if direction is None:
                direction = z
            else:
                past = max(float((old_z * old_force).sum()), 1e-300)
                keep = float((z * (f - old_force)).sum()) / past
                direction = z + max(keep, 0.0) * direction
                if float((direction * f).sum()) <= 0:
                    direction = z
            bend = float((direction * springs.apply(direction)).sum())
            if bend <= 1e-300:
                break
            # One step length for the whole net.
            move = np.moveaxis(float((direction * f).sum()) / bend * direction, 0, 2)
            old_force, old_z = f, z
        y, scale = guard(x, move, tri)
        limited = int((scale < 1).sum())
        cut += limited
        if limited:
            direction = None
        momentum = y - x
        x = y
    if trace:
        wh, wv = spring_weights(monitor, x)
        trace(settings.steps, x, wh, wv, spring_force(x, wh, wv))
    return x, cut


class Sliding:
    def __init__(self, name, settings):
        self.name, self.settings = name, settings
        self.privileged = settings.current
        self.trace = None      # set by the audit; receives (frame, monitor, step, ...)

    def reset(self, info):
        self.x = bench.lattice(self.settings.side)
        self.tri = bench.lattice_triangles(self.settings.side)
        self.values = None
        self.old = self.older = None

    def monitor(self, meter):
        """Spring stiffness over the plane, or None before the first samples."""
        s = self.settings
        shift = np.zeros(2)
        if s.current:
            steep = steepness(meter.oracle(MONITOR))
        elif self.values is None:
            return None, shift
        else:
            index, weights = bench.rasterize(self.x.reshape(-1, 2), self.tri, MONITOR)
            image = bench.interpolate(index, weights, self.tri, self.values)
            steep = steepness(image.reshape(MONITOR, MONITOR))
            self.older, self.old = self.old, steep
            if s.predict and self.older is not None:
                shift = shift_between(self.older, self.old)
                if shift.any():
                    centers = bench.pixel_centers(MONITOR).reshape(MONITOR, MONITOR, 2)
                    moved = sample_grid(steep, centers - shift / MONITOR, outside=0.0)
                    steep = np.maximum(moved, s.hedge * steep)
        return 1.0 + (s.contrast - 1.0) * blur(steep, s.blur), shift

    def step(self, frame, meter):
        monitor, shift = self.monitor(meter)
        cut = 0
        if monitor is not None:
            trace = self.trace and (lambda *a: self.trace(frame, monitor, *a))
            self.x, cut = relax(self.x, self.tri, monitor, self.settings, trace)
        xy = self.x.reshape(-1, 2).copy()
        self.values = meter.query(xy)
        return bench.Frame(xy, self.tri, self.values, np.zeros(len(xy), int),
                           {"cut": cut, "shift": [float(v) for v in shift]})


# Untuned starting values. run.py picks the final ones on the dev split.
DEFAULTS = {
    "slide_plain_5": Settings(5),
    "slide_plain_40": Settings(40),
    "slide_plain_150": Settings(150),
    "slide_multi_5": Settings(5, "multiscale"),
    "slide_predict_5": Settings(5, "multiscale", predict=True),
}

"""slide2d-v1: moving shadows on a plane, reconstructed from a triangle mesh of
light samples. Scenes, the light meter, mesh checks and scoring.

NumPy only. A method sees the scene through LightMeter and nothing else.
See README.md for the contract.
"""
import math
import time
from dataclasses import dataclass, field

import numpy as np

VERSION = 1
SIDE = 48
CELL = 1.0 / (SIDE - 1)
BUDGET = SIDE * SIDE
FRAMES = 48
WARMUP = 8
EVENT = 28
PAD = 8          # scenes are defined this many frames beyond both ends
RES = 384        # scoring pixels across: 8 per lattice cell
LAG_EVERY = 4    # lag is measured on every fourth frame
AMBIENT = 0.08   # light left in full shadow, as a fraction of unshadowed light


# ---------------------------------------------------------------- shapes

def _ngon(count, radius, center=(0.0, 0.0), phase=0.0):
    a = phase + 2 * np.pi * np.arange(count) / count
    return np.stack((center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)), 1)


def _profile(points):
    """Mirror a right-hand (half width, height) profile, bottom to top."""
    right = np.array(points, float)
    left = right[::-1] * (-1.0, 1.0)
    return np.concatenate((right, left))


def _star(count, outer, inner):
    a = np.pi / 2 + np.pi * np.arange(2 * count) / count
    r = np.where(np.arange(2 * count) % 2 == 0, outer, inner)
    return np.stack((r * np.cos(a), r * np.sin(a)), 1)


# Each shape is a list of simple polygons; the shadow is their union.
# Local height runs from -0.5 (contact with the plane) to 0.5.
SHAPES = {
    "bottle": [_profile([(.16, -.5), (.18, -.46), (.18, .08), (.15, .18), (.07, .28),
                         (.06, .42), (.075, .43), (.075, .5)])],
    "box": [_profile([(.3, -.5), (.3, .5)])],
    "disc": [_ngon(28, .42)],
    "wedge": [np.array([(-.4, -.5), (.4, -.5), (.1, .5)])],
    "ell": [np.array([(-.35, -.5), (.35, -.5), (.35, -.2), (-.05, -.2), (-.05, .5), (-.35, .5)])],
    # Never used for training or tuning.
    "goblet": [_profile([(.2, -.5), (.2, -.46), (.03, -.42), (.03, -.05), (.17, .06),
                         (.24, .22), (.21, .5)])],
    "star": [_star(5, .5, .2)],
    "fork": [np.array([(-.06, -.5), (.06, -.5), (.06, -.05), (.3, -.05), (.3, .5), (.2, .5),
                       (.2, .08), (.05, .08), (.05, .5), (-.05, .5), (-.05, .08), (-.2, .08),
                       (-.2, .5), (-.3, .5), (-.3, -.05), (-.06, -.05)])],
    "pair": [_ngon(20, .2, (-.27, -.15)), _ngon(20, .24, (.25, .15))],
}
SEEN_SHAPES = ("bottle", "box", "disc", "wedge", "ell")
UNSEEN_SHAPES = ("goblet", "star", "fork", "pair")
SEEN_MOTIONS = ("still", "steady", "accelerate", "stop", "reverse", "vanish", "appear")
UNSEEN_MOTIONS = ("orbit", "swing", "dart")
EVENT_MOTIONS = ("stop", "reverse", "vanish", "appear")
SPLITS = {
    "train": (0, SEEN_SHAPES, SEEN_MOTIONS),
    "dev": (1, SEEN_SHAPES, SEEN_MOTIONS),
    "test_seen": (2, SEEN_SHAPES, SEEN_MOTIONS),
    "test_shape": (3, UNSEEN_SHAPES, SEEN_MOTIONS),
    "test_motion": (4, SEEN_SHAPES, UNSEEN_MOTIONS),
    "test_both": (5, UNSEEN_SHAPES, UNSEEN_MOTIONS),
}


def polygon_distance(points, polygons):
    """Signed distance to a union of polygons, positive outside.

    Exact outside the union and inside any one polygon that does not overlap others.
    """
    result = np.full(len(points), np.inf)
    px, py = points[:, 0], points[:, 1]
    for polygon in polygons:
        nearest = np.full(len(points), np.inf)
        inside = np.zeros(len(points), bool)
        for a, b in zip(polygon, np.roll(polygon, -1, 0)):
            ex, ey = b - a
            wx, wy = px - a[0], py - a[1]
            u = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0.0, 1.0)
            nearest = np.minimum(nearest, (wx - u * ex) ** 2 + (wy - u * ey) ** 2)
            if a[1] != b[1]:
                crosses = (a[1] > py) != (b[1] > py)
                inside ^= crosses & (wx < wy * ex / ey)
        distance = np.sqrt(nearest)
        result = np.minimum(result, np.where(inside, -distance, distance))
    return result


# ---------------------------------------------------------------- scenes

@dataclass
class Scene:
    name: str
    shape: str
    motion: str
    soft: bool
    center: np.ndarray    # (frames + 2 PAD, 2)
    angle: np.ndarray
    scale: np.ndarray     # (frames + 2 PAD, 2): width, height
    opacity: np.ndarray
    lamp: np.ndarray      # (frames + 2 PAD, 2)
    lamp_height: float
    width: tuple          # edge blur at the bottom and top of the shape, in plane units

    def _index(self, frame):
        if not -PAD <= frame < FRAMES + PAD:
            raise IndexError(f"frame {frame} is outside the scene")
        return frame + PAD

    def evaluate(self, frame, xy):
        """Light and signed distance to the shadow outline (inf without a shadow)."""
        i = self._index(frame)
        xy = np.asarray(xy, float).reshape(-1, 2)
        falloff = 1.0 + ((xy - self.lamp[i]) ** 2).sum(1) / self.lamp_height ** 2
        light = 1.0 / falloff ** 2
        if self.opacity[i] == 0:
            return light, np.full(len(xy), np.inf)
        c, s = math.cos(self.angle[i]), math.sin(self.angle[i])
        turn = np.array(((c, s), (-s, c)))   # row vectors: local @ turn = world
        polygons = [p * self.scale[i] @ turn + self.center[i] for p in SHAPES[self.shape]]
        distance = polygon_distance(xy, polygons)
        if self.soft:
            up = np.clip((xy - self.center[i]) @ turn[1] / self.scale[i, 1] + 0.5, 0, 1)
            blur = self.width[0] + (self.width[1] - self.width[0]) * up
            u = np.clip(0.5 + distance / blur, 0, 1)
            visible = u * u * (3 - 2 * u)
        else:
            visible = (distance > 0).astype(float)
        blocked = self.opacity[i] * (1 - visible)
        return light * (1 - (1 - AMBIENT) * blocked), distance

    def light(self, frame, xy):
        return self.evaluate(frame, xy)[0]


def scene_count(split, repeats=1):
    _, _, motions = SPLITS[split]
    return 2 * len(motions) * repeats


def make_scene(split, index):
    """Every 2 * len(motions) indices cover each motion with hard and soft edges."""
    code, shapes, motions = SPLITS[split]
    rng = np.random.default_rng([VERSION, code, index])
    motion = motions[index // 2 % len(motions)]
    soft = bool(index % 2)
    block = index // (2 * len(motions))
    # Hard and soft versions of a slot use different shapes; repeats move on.
    shape = shapes[(index // 2 + 2 * (index % 2) + block) % len(shapes)]

    t = np.arange(-PAD, FRAMES + PAD, dtype=float)
    n = len(t)
    speed = CELL * rng.uniform(0.25, 0.9)
    heading = rng.uniform(0, 2 * np.pi)
    size = rng.uniform(0.28, 0.42)
    stretch = rng.uniform(0.9, 1.5)
    base_angle = rng.uniform(-np.pi, np.pi)
    angle = np.full(n, base_angle)
    scale = np.tile((size, size * stretch), (n, 1))
    opacity = np.ones(n)
    along = np.array((math.cos(heading), math.sin(heading)))

    if motion in ("steady", "vanish", "appear"):
        path = speed * t[:, None] * along
        if motion == "vanish":
            opacity[t >= EVENT] = 0
        if motion == "appear":
            opacity[t < EVENT] = 0
    elif motion == "still":
        path = np.zeros((n, 2))
    elif motion == "accelerate":
        u = np.clip(t, 0, None)
        path = speed * (0.3 * t + 0.7 * u * u / FRAMES)[:, None] * along
    elif motion == "stop":
        path = speed * np.minimum(t, EVENT)[:, None] * along
    elif motion == "reverse":
        path = speed * np.where(t <= EVENT, t, 2 * EVENT - t)[:, None] * along
    elif motion == "orbit":
        radius = 0.18
        turn = heading + speed / radius * t * rng.choice((-1, 1))
        path = radius * np.stack((np.cos(turn), np.sin(turn)), 1)
        angle = base_angle + (turn - heading)
    elif motion == "swing":
        arm, reach = 0.35, rng.uniform(0.35, 0.6)
        swing = reach * np.sin(speed / (arm * reach) * t + rng.uniform(0, 2 * np.pi))
        path = arm * np.stack((np.sin(swing + heading), -np.cos(swing + heading)), 1)
        angle = base_angle + swing
        scale = scale * np.stack((np.ones(n), 1 + 0.3 * np.sin(swing / reach)), 1)
    elif motion == "dart":
        velocity = np.zeros((n, 2))
        i = 0
        while i < n:
            hold = int(rng.integers(6, 11))
            direction = rng.uniform(0, 2 * np.pi)
            rate = CELL * rng.uniform(0.0, 0.9)
            velocity[i:i + hold] = rate * np.array((math.cos(direction), math.sin(direction)))
            i += hold
        path = np.cumsum(velocity, 0)
    else:
        raise ValueError(motion)

    middle = path[PAD:PAD + FRAMES]
    path = path - 0.5 * (middle.min(0) + middle.max(0))
    center = 0.5 + rng.uniform(-0.07, 0.07, 2) + path
    lamp = rng.uniform(0.2, 0.8, 2) + 0.002 * t[:, None] * np.array(
        (math.cos(heading + 1), math.sin(heading + 1)))
    width = (CELL * rng.uniform(0.2, 0.6), CELL * rng.uniform(2.0, 4.0))
    return Scene(f"{split}/{index}", shape, motion, soft, center, angle, scale, opacity,
                 lamp, rng.uniform(0.9, 1.4), width)


# ---------------------------------------------------------------- what methods see

class BudgetExceeded(RuntimeError):
    pass


@dataclass
class RunInfo:
    frames: int = FRAMES
    budget: int = BUDGET
    cell: float = CELL


@dataclass
class Frame:
    xy: np.ndarray       # (n, 2)
    tri: np.ndarray      # (m, 3), counter-clockwise
    values: np.ndarray   # (n,)
    age: np.ndarray      # (n,): frames since queried at this position; -1 = estimated
    info: dict = field(default_factory=dict)


class LightMeter:
    """The only access to light. Counts every point and hides the scene."""

    def __init__(self, scene, budget=BUDGET, privileged=False):
        self.__scene = scene
        self.budget = budget
        self.privileged = privileged
        self.frame = None
        self.seconds = 0.0
        self.total = 0
        self.used = 0
        self.calls = 0
        self.oracle_points = 0
        self.tags = {}

    def begin(self, frame):
        self.frame = frame
        self.used = 0
        self.calls = 0       # separate requests; later ones may wait for earlier light
        self.seconds = 0.0
        self.tags = {}

    def query(self, xy, tag="vertex"):
        start = time.perf_counter()
        xy = np.asarray(xy, float).reshape(-1, 2)
        count = len(xy)
        if self.used + count > self.budget:
            raise BudgetExceeded(f"frame {self.frame}: {self.used} + {count} > {self.budget}")
        if not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1).any():
            raise ValueError("queries must be finite and on the plane")
        self.calls += count > 0
        self.used += count
        self.total += count
        self.tags[tag] = self.tags.get(tag, 0) + count
        values = self.__scene.light(self.frame, xy)
        self.seconds += time.perf_counter() - start
        return values

    def oracle(self, res):
        """Dense current image for privileged diagnostics. Never for a ranked method."""
        if not self.privileged:
            raise PermissionError("only privileged methods may see the current image")
        start = time.perf_counter()
        self.oracle_points += res * res
        image = self.__scene.light(self.frame, pixel_centers(res)).reshape(res, res)
        self.seconds += time.perf_counter() - start
        return image


# ---------------------------------------------------------------- meshes

def lattice(n=SIDE):
    """Regular (n, n, 2) positions, indexed [row y, column x]."""
    a = np.linspace(0.0, 1.0, n)
    return np.stack(np.meshgrid(a, a), -1)


def lattice_triangles(n=SIDE):
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return np.concatenate((np.stack((a, b, c), 1), np.stack((a, c, d), 1)))


def signed_areas(xy, tri):
    a, b, c = xy[tri[:, 0]], xy[tri[:, 1]], xy[tri[:, 2]]
    return 0.5 * ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                  - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))


def edge_counts(tri):
    edges = np.sort(np.concatenate((tri[:, (0, 1)], tri[:, (1, 2)], tri[:, (2, 0)])), 1)
    return np.unique(edges, axis=0, return_counts=True)


def check_mesh(xy, tri, eps=1e-12):
    """Raise unless the triangles tile the unit square exactly once."""
    if not np.isfinite(xy).all() or (xy < 0).any() or (xy > 1).any():
        raise ValueError("vertex outside the plane")
    areas = signed_areas(xy, tri)
    if areas.min() <= eps:
        raise ValueError(f"flipped or empty triangle, area {areas.min():.3g}")
    if abs(areas.sum() - 1) > 1e-9:
        raise ValueError(f"areas sum to {areas.sum():.12f}")
    edges, counts = edge_counts(tri)
    if counts.max() > 2:
        raise ValueError("an edge has more than two triangles")
    a, b = xy[edges[counts == 1, 0]], xy[edges[counts == 1, 1]]
    border = ((a == b) & ((a == 0) | (a == 1))).any(1)
    if not border.all():
        raise ValueError("gap or T-junction inside the plane")


def pixel_centers(res):
    a = (np.arange(res) + 0.5) / res
    return np.stack(np.meshgrid(a, a), -1).reshape(-1, 2)


def rasterize(xy, tri, res, chunk=4_000_000):
    """Triangle index and barycentric weights at each pixel center.

    Row-major, y first. Uncovered pixels have index -1. Works for any mesh.
    """
    p = xy[tri]
    low = np.clip(np.ceil(p.min(1) * res - 0.5 - 1e-9), 0, res).astype(np.int64)
    high = np.clip(np.floor(p.max(1) * res - 0.5 + 1e-9), -1, res - 1).astype(np.int64)
    span = np.maximum(high - low + 1, 0)
    count = span[:, 0] * span[:, 1]
    index = np.full(res * res, -1, np.int64)
    weights = np.zeros((res * res, 3))
    ends = np.cumsum(count)
    start = 0
    while start < len(tri):
        base = ends[start - 1] if start else 0
        stop = max(start + 1, int(np.searchsorted(ends, base + chunk, "right")))
        ids = np.arange(start, stop)
        owner = np.repeat(ids, count[start:stop])
        if len(owner):
            offset = np.arange(len(owner)) - np.repeat(ends[ids] - count[ids] - base, count[ids])
            col = low[owner, 0] + offset % span[owner, 0]
            row = low[owner, 1] + offset // span[owner, 0]
            q = np.stack(((col + 0.5) / res, (row + 0.5) / res), 1)
            a, b, c = p[owner, 0], p[owner, 1], p[owner, 2]
            area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
            wb = ((q[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (q[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / area
            wc = ((b[:, 0] - a[:, 0]) * (q[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (q[:, 0] - a[:, 0])) / area
            wa = 1 - wb - wc
            hit = (wa >= -1e-9) & (wb >= -1e-9) & (wc >= -1e-9)
            pixel = (row * res + col)[hit]
            index[pixel] = owner[hit]
            weights[pixel] = np.stack((wa, wb, wc), 1)[hit]
        start = stop
    return index, weights


def interpolate(index, weights, tri, values):
    return (weights * values[tri[index]]).sum(1)


# ---------------------------------------------------------------- scoring

class References:
    """Dense truth for one scene, shared by every method scored on it."""

    def __init__(self, scene, res=RES):
        self.scene, self.res = scene, res
        self.points = pixel_centers(res)
        self.cache = {}

    def __call__(self, frame):
        if frame not in self.cache:
            light, distance = self.scene.evaluate(frame, self.points)
            self.cache[frame] = light.astype(np.float32), distance.astype(np.float32)
        return self.cache[frame]


BAND = 1.5 * CELL
LAGS = range(-3, 7)


def score_frame(refs, frame, out, previous=None, lags=True, reuse=None):
    """Errors for one frame. `previous` is the image returned for the last frame."""
    index, weights = reuse or rasterize(out.xy, out.tri, refs.res)
    if (index < 0).any():
        raise ValueError(f"{int((index < 0).sum())} uncovered pixels")
    image = interpolate(index, weights, out.tri, out.values)
    truth, distance = refs(frame)
    error = np.abs(image - truth)
    norm = float(truth.mean())
    result = {
        "rel_l1": float(error.mean()) / norm,
        "rel_rmse": float(np.sqrt((error ** 2).mean())) / norm,
        "edge_l1": None, "swept_l1": None, "flicker": None,
        "image_lag": None, "placement_lag": None,
    }
    band = np.abs(distance) < BAND
    if band.any():
        result["edge_l1"] = float(error[band].mean()) / norm
    shadow = distance < 0
    swept = np.zeros_like(shadow)
    for back in range(1, 5):
        swept |= (refs(frame - back)[1] < 0) != shadow
    if swept.any():
        result["swept_l1"] = float(error[swept].mean()) / norm
    last = refs(frame - 1)[0]
    if previous is not None:
        result["flicker"] = float(np.abs((image - previous) - (truth - last)).mean()) / norm
    # Lag is undefined unless the shadow outline moved since the last frame.
    if lags and ((refs(frame - 1)[1] < 0) != shadow).any():
        shifts = [k for k in LAGS if -PAD <= frame - k < FRAMES + PAD]
        # Image lag: which moment does the picture look most like?
        errors = [float(np.abs(image - refs(frame - k)[0]).mean()) for k in shifts]
        result["image_lag"] = shifts[int(np.argmin(errors))]
        # Placement lag: for which moment are the points best placed? Uses fresh
        # light for every candidate, so it separates stale points from stale values.
        errors = []
        for k in shifts:
            values = refs.scene.light(frame - k, out.xy)
            target = refs(frame - k)[0]
            guess = interpolate(index, weights, out.tri, values)
            errors.append(float(np.abs(guess - target).mean()) / float(target.mean()))
        result["placement_lag"] = shifts[int(np.argmin(errors))]
    return result, image


def _average(rows, key):
    values = [row[key] for row in rows if row[key] is not None]
    return float(np.mean(values)) if values else None


def settle_frames(series):
    """Frames after the event until error stays within 10% of its final level."""
    after = np.asarray(series[EVENT:])
    limit = 1.1 * np.median(after[-6:])
    late = np.flatnonzero(after > limit)
    return int(late[-1] + 1) if len(late) else 0


ERRORS = ("rel_l1", "rel_rmse", "edge_l1", "swept_l1", "flicker", "image_lag", "placement_lag")


def verify_values(scene, frame, out, meter):
    """Check claimed samples against the scene."""
    n = len(out.xy)
    if out.values.shape != (n,) or out.age.shape != (n,) or not np.isfinite(out.values).all():
        raise ValueError("values and age need one finite entry per vertex")
    if int((out.age == 0).sum()) > meter.used:
        raise ValueError("more fresh vertices than queries")
    for age in np.unique(out.age[out.age >= 0]):
        if age > frame:
            raise ValueError("a sample is older than the run")
        mask = out.age == age
        if np.abs(scene.light(frame - int(age), out.xy[mask]) - out.values[mask]).max() > 1e-5:
            raise ValueError(f"values marked age {age} do not match the light at that time")


def run_method(method, scene, res=RES, budget=BUDGET, refs=None, lags=True, watch=None):
    """Run one scene from a cold start. `watch(frame, out)` is for diagnostics only."""
    refs = refs or References(scene, res)
    meter = LightMeter(scene, budget, bool(method.privileged))
    method.reset(RunInfo(FRAMES, budget, CELL))
    rows, previous = [], None
    for frame in range(FRAMES):
        meter.begin(frame)
        start = time.perf_counter()
        out = method.step(frame, meter)
        seconds = time.perf_counter() - start - meter.seconds
        check_mesh(out.xy, out.tri)
        verify_values(scene, frame, out, meter)
        row, previous = score_frame(refs, frame, out, previous, lags and frame % LAG_EVERY == 0)
        row.update(method_ms=1000 * seconds, query_ms=1000 * meter.seconds,
                   queries=meter.used, query_calls=meter.calls,
                   batches=out.info.get("batches"), tags=dict(meter.tags), vertices=len(out.xy),
                   min_area=float(signed_areas(out.xy, out.tri).min()),
                   info=out.info)
        rows.append(row)
        if watch:
            watch(frame, out)
    scored = rows[WARMUP:]
    series = [row["rel_l1"] for row in rows]
    summary = {key: _average(scored, key) for key in ERRORS}
    summary.update(
        after_event_l1=float(np.mean(series[EVENT:EVENT + 6])),
        warmup_l1=float(np.mean(series[:WARMUP])),
        settle=settle_frames(series) if scene.motion in EVENT_MOTIONS else None,
        method_ms=float(np.median([row["method_ms"] for row in scored])),
        query_ms=float(np.median([row["query_ms"] for row in scored])),
        query_calls=_average(scored, "query_calls"),
        batches=_average(scored, "batches"),      # as reported by the method, if it does
        max_queries=max(row["queries"] for row in rows),
        total_queries=meter.total, oracle_points=meter.oracle_points)
    return {"benchmark": f"slide2d-v{VERSION}", "scene": scene.name, "shape": scene.shape,
            "motion": scene.motion, "soft": scene.soft, "method": method.name,
            "privileged": bool(method.privileged), "res": res, "budget": budget,
            "summary": summary, "series": series, "frames": rows}


def paired_ratio(results, method, baseline, key="rel_l1", draws=10_000, seed=0):
    """Mean error of method / mean error of baseline, with a 95% scene bootstrap."""
    table = {}
    for row in results:
        table.setdefault(row["scene"], {})[row["method"]] = row["summary"][key]
    pairs = np.array([(v[method], v[baseline]) for v in table.values()
                      if v.get(method) is not None and v.get(baseline) is not None])
    if not len(pairs):
        return None
    pick = np.random.default_rng(seed).integers(0, len(pairs), (draws, len(pairs)))
    means = pairs[pick].mean(1)
    ratio = means[:, 0] / means[:, 1]
    return {"ratio": float(pairs[:, 0].mean() / pairs[:, 1].mean()),
            "low": float(np.quantile(ratio, 0.025)), "high": float(np.quantile(ratio, 0.975)),
            "scenes": len(pairs), "wins": int((pairs[:, 0] < pairs[:, 1]).sum())}

"""Single-channel diffuse transport with an occluder moving on a straight rail.

The static room rays are clipped against the y-z extent of the moving cube
once. Retain only those segments that can cross its track. Rays starting on
the moving cube are traced each frame. Use the original radiosity inverse as
a preconditioner and compare with rebuilding the inverse at each position.
"""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np


def surface_rays(grid, spp, inward, rng):
    """Uniform area samples and cosine-weighted directions in a unit cube."""
    ids = np.repeat(np.arange(6 * grid**2), spp)
    face, cell = divmod(ids, grid**2)
    axis, side = divmod(face, 2)
    u, v = (axis + 1) % 3, (axis + 2) % 3
    index = np.arange(len(ids))
    p = np.empty((len(ids), 3))
    p[index, axis] = side
    p[index, u] = (cell // grid + rng.random(len(ids))) / grid
    p[index, v] = (cell % grid + rng.random(len(ids))) / grid
    r2 = rng.random(len(ids))
    angle = 2 * np.pi * rng.random(len(ids))
    d = np.empty_like(p)
    d[index, axis] = (1 - 2 * side) * (1 if inward else -1) * np.sqrt(1 - r2)
    d[index, u] = np.sqrt(r2) * np.cos(angle)
    d[index, v] = np.sqrt(r2) * np.sin(angle)
    return p, d


def hit_ids(points, axis, side, grid):
    i = np.arange(len(points))
    uv = np.clip((points * grid).astype(int), 0, grid - 1)
    return ((2 * axis + side) * grid + uv[i, (axis + 1) % 3]) * grid + uv[i, (axis + 2) % 3]


def wall_hits(p, d, grid):
    dist = ((d > 0) - p) / d
    axis = dist.argmin(1)
    i = np.arange(len(p))
    end = dist[i, axis]
    hits = hit_ids(p + end[:, None] * d, axis, d[i, axis] > 0, grid)
    return end, hits


def cube_hits(p, d, lo, size, grid):
    a, b = (lo - p) / d, (lo + size - p) / d
    near = np.minimum(a, b)
    entry = near.max(1)
    accept = np.flatnonzero(entry < np.maximum(a, b).min(1))
    axis = near[accept].argmax(1)
    local = (p[accept] + entry[accept, None] * d[accept] - lo) / size
    return accept, hit_ids(local, axis, d[accept, axis] < 0, grid)


class Rail:
    def __init__(self, seed, grid=8, cube=3, spp=1024, size=.28):
        rng = np.random.default_rng(seed)
        self.grid, self.cube, self.spp, self.size = grid, cube, spp, size
        self.wall = 6 * grid**2
        self.n = self.wall + 6 * cube**2
        self.p, self.d = surface_rays(grid, spp, True, rng)
        self.moving, self.outward = surface_rays(cube, spp, False, rng)
        end, self.original = wall_hits(self.p, self.d, grid)
        self.lo_yz = np.array([.43, .36])
        a = (self.lo_yz - self.p[:, 1:]) / self.d[:, 1:]
        b = (self.lo_yz + size - self.p[:, 1:]) / self.d[:, 1:]
        entry = np.maximum(0, np.minimum(a, b).max(1))
        exit_at = np.minimum(end, np.maximum(a, b).min(1))
        self.candidates = i = np.flatnonzero(entry < exit_at)
        x0 = self.p[i, 0] + entry[i] * self.d[i, 0]
        x1 = self.p[i, 0] + exit_at[i] * self.d[i, 0]
        self.left, self.right = np.minimum(x0, x1), np.maximum(x0, x1)
        self.empty = self.histogram(self.original, self.wall)
        # Fixed ceiling emitter, plus differing diffuse wall and cube materials.
        self.rho = np.repeat([.74, .45, .62, .81, .71, .58], grid**2)
        self.rho = np.r_[self.rho, np.full(self.n - self.wall, .68)]
        self.emission = np.zeros(self.n)
        mid = slice(grid // 2 - 1, grid // 2 + 1)
        self.emission[:self.wall].reshape(6, grid, grid)[3, mid, mid] = 6.

    def histogram(self, hits, rows):
        indices = np.arange(len(hits)) // self.spp * self.n + hits
        return np.bincount(indices, minlength=rows * self.n).reshape(rows, self.n)

    def brute(self, x):
        """Retest every wall ray against the blocker. Reuse the static wall hits."""
        lo = np.r_[x, self.lo_yz]
        ids, hit = cube_hits(self.p, self.d, lo, self.size, self.cube)
        hits = self.original.copy()
        hits[ids] = self.wall + hit
        _, moving = wall_hits(lo + self.moving * self.size, self.outward, self.grid)
        return self.histogram(np.r_[hits, moving], self.n) / self.spp

    def transport(self, x, verify=False):
        if not 0 < x < 1 - self.size:
            raise ValueError("The blocker must be entirely inside the room")
        lo = np.r_[x, self.lo_yz]
        ids = self.candidates[(self.left < x + self.size) & (self.right > x)]
        take, hit = cube_hits(self.p[ids], self.d[ids], lo, self.size, self.cube)
        ids = ids[take]
        if verify:
            all_ids, all_hits = cube_hits(self.p, self.d, lo, self.size, self.cube)
            np.testing.assert_array_equal(ids, all_ids)
            np.testing.assert_array_equal(hit, all_hits)
        # Base counts represent the empty room. Previously blocked connections
        # are automatically restored when the cube moves away.
        rows = ids // self.spp
        counts = self.empty.copy()
        np.add.at(counts, (rows, self.original[ids]), -1)
        np.add.at(counts, (rows, self.wall + hit), 1)
        _, moving = wall_hits(lo + self.moving * self.size, self.outward, self.grid)
        block = self.histogram(moving, self.n - self.wall)
        return np.concatenate((counts, block)) / self.spp, len(ids) / len(self.p)

def step(a, b, x, inverse):
    """Project the preconditioned direction onto feasible radiance, then search."""
    r = b - a @ x
    d = np.maximum(inverse @ r, -x)
    ad = a @ d
    alpha = np.clip((r @ ad) / max(ad @ ad, 1e-30), 0, 1)
    return x + alpha * d


def time_ms(call, samples):
    call()
    times = []
    for _ in range(samples):
        start = perf_counter()
        call()
        times.append(1000 * (perf_counter() - start))
    return median(times)


def trial(seed, spp, timing=True):
    room = Rail(seed, spp=spp)
    eye = np.eye(room.n)
    # Fixed orientation. 12 smooth moves, one jump, then a reverse motion.
    path = [*np.linspace(.07, .38, 13), .64, *np.linspace(.62, .18, 12)]
    records = []
    for frame, x in enumerate(path):
        f, fraction = room.transport(x)
        np.testing.assert_array_equal(f, room.brute(x))
        t = room.rho[:, None] * f
        a, b = eye - t, t @ room.emission
        truth = np.linalg.solve(a, b)
        if frame == 0:
            inverse = np.linalg.inv(a)
            history = {key: truth for key in ("one", "two", "three", "plain3", "plain6")}
            continue

        def error(y):
            return 100 * np.linalg.norm(y - truth) / np.linalg.norm(truth)

        row = dict(frame=frame, fraction=fraction, start=error(history["two"]))
        y0 = history["two"]
        for key, count in [("one", 1), ("two", 2), ("three", 3), ("plain3", 3), ("plain6", 6)]:
            y = history[key]
            for _ in range(count):
                y = b + t @ y if key.startswith("plain") else step(a, b, y, inverse)
            row[key] = error(y)
            history[key] = y
        if timing:
            def two_steps():
                return step(a, b, step(a, b, y0, inverse), inverse)

            row.update(brute_ms=time_ms(lambda: room.brute(x), 3),
                       transport_ms=time_ms(lambda: room.transport(x), 3),
                       exact_ms=time_ms(lambda: np.linalg.solve(a, b), 5),
                       reuse_ms=time_ms(two_steps, 9))
        records.append(row)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spp", type=int, default=1024)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("rail.json"))
    args = parser.parse_args()
    data = [trial(seed, args.spp) for seed in (10138, 80722, 190271)]
    result = dict(spp=args.spp, seeds=[10138, 80722, 190271])
    for name, jump in (("smooth", False), ("jump", True)):
        rows = [r for trial_rows in data for r in trial_rows if (r["frame"] == 13) == jump]
        result[name] = {k: round(float((median if k.endswith("_ms") else np.mean)
                                      ([r[k] for r in rows])), 6)
                        for k in rows[0] if k != "frame"}
    print(json.dumps(result, indent=2))
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

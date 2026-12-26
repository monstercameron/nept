"""Adaptive, non-learned controls for the sliding light-sample study (slide2d-v1). NumPy only.

Needs research/sliding_samples (bench.py) on sys.path. Every method follows its contract: reset(info), then
step(frame, meter) -> Frame once per frame. For its run.py: --extra adaptive:make_methods

adaptive_pilot      pays for a coarse grid of the current frame, then adds samples in batches where light bends
adaptive_reuse      the same, but keeps older samples that pass paid rechecks
adaptive_history    places all samples from earlier frames only, then queries once
adaptive_oracle     PRIVILEGED: places samples from the uncharged current image. Shows what placement could give

All of them grow the same mesh of right triangles (newest-vertex bisection). It never has T-junctions, and each
vertex is one light sample. Nothing here reads the scene, its motion or a reference.
"""
from dataclasses import dataclass, replace
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

import bench
from bench import Frame

TUNED = Path(__file__).resolve().parent/"adaptive_tuned.json"


@dataclass(frozen=True)
class Settings:
    base: int = 16                                                # pilot cells per side, (base+1)^2 pilots
    levels: int = 5                                               # halvings: shortest side is 1/(base*2^levels)
    power: float = 1.                                             # 1 aims at mean absolute error, 2 at squared error
    cut: float = .25                                              # a batch takes splits within this factor of the best
    rounds: int = 24                                              # most dependent batches per frame
    explore: float = .05                                          # budget share that looks where nothing was seen
    lead: float = .10                                             # largest share that checks predicted edge positions
    predict: bool = True                                          # False: edges are assumed to stay where they were
    reach: float = .15                                            # longest edge move per frame that is matched
    hedge: float = 1.                                             # history only: band width in units of recent error
    edge: float = .05                                             # contrast across a small triangle that makes an edge
    recheck: int = 8                                              # paid rechecks per pilot cell with an old edge
    recheck_share: float = .35                                    # largest budget share for them
    tolerance: float = .01                                        # change, as a share of peak light, that voids a cell
    max_age: int = 24                                             # older samples are dropped
    vertices: int | None = None                                   # storage cap; None leaves only the light budget
    oracle_res: int = 1024
    seed: int = 0


class Mesh:
    """Nodes are numbered y*width+x on the finest lattice. Triangles are (apex, b, c), counter-clockwise, and are
    split at the middle of b-c, their longest side."""

    def __init__(self, s):
        self.s, self.step = s, 1 << s.levels
        self.size, self.deepest = s.base*self.step, 2*s.levels
        self.width = self.size+1
        self.value = np.zeros(self.width**2)
        self.known, self.active, self.fresh = (np.zeros(self.width**2, bool) for _ in range(3))
        self.rounds = 0

    def xy(self, nodes):
        return np.stack([nodes % self.width, nodes//self.width], 1)/self.size

    def look(self, nodes, light, tag):
        """Fill in nodes that have no value yet."""
        nodes = nodes[~self.known[nodes]]
        if len(nodes):
            self.value[nodes] = light(nodes, tag)
            self.known[nodes] = self.fresh[nodes] = True

    def start(self, light):
        """The pilot grid, two triangles per cell with alternating diagonals."""
        b = self.s.base
        y, x = np.mgrid[:b+1, :b+1]*self.step
        ids = y*self.width+x
        self.look(ids.ravel(), light, "pilot")
        self.active[ids] = True
        p, q, r, t = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
        even = np.add.outer(np.arange(b), np.arange(b)) % 2 == 0
        odd = ~even
        self.tri = np.concatenate([np.stack([m[k] for m in tri], 1) for k, tri in (
            (even, (q, r, p)), (even, (t, p, r)), (odd, (p, q, t)), (odd, (r, t, q)))])
        self.depth = np.zeros(len(self.tri), np.int64)
        # Distance of each pilot from the average of its neighbours, the error a grid twice as coarse would have.
        v = self.pilot = self.value[ids]
        bend = np.zeros_like(v)
        bend[1:-1] = np.abs(v[1:-1]-(v[:-2]+v[2:])/2)
        bend[:, 1:-1] = np.maximum(bend[:, 1:-1], np.abs(v[:, 1:-1]-(v[:, :-2]+v[:, 2:])/2))
        self.bend = bend[self.tri//self.width//self.step, self.tri % self.width//self.step].max(1)
        four, bends = (np.stack([a[:-1, :-1], a[:-1, 1:], a[1:, :-1], a[1:, 1:]]) for a in (v, bend))
        self.peak = float(np.abs(v).max())
        self.cell = np.minimum(four.max(0)-four.min(0), 2*bends.max(0))

    # ---- growing ------------------------------------------------------------

    def parents(self, nodes):
        """Missing vertices that must exist before each node can split both triangles beside it."""
        y, x = np.divmod(nodes, self.width)
        lx, ly = (np.where(a % self.step == 0, self.step, a & -a) for a in (x, y))
        h = np.minimum(lx, ly)
        middle, side = (lx == ly) & (2*h < self.step), lx != ly   # centre of a square, middle of an upright side
        turn = np.where(((x-h)//(2*h)+(y-h)//(2*h)) % 2 == 0, h, -h)
        dx = np.where(middle, turn, np.where(lx < ly, 0, h))
        dy = np.where(middle, -h, np.where(lx < ly, h, 0))
        has = middle | side
        px, py = (np.concatenate([(a+d)[has], (a-d)[has]]) for a, d in ((x, dx), (y, dy)))
        ok = (px >= 0) & (px <= self.size) & (py >= 0) & (py <= self.size)
        found = np.unique(py[ok]*self.width+px[ok])
        return found[~self.active[found]]

    def closure(self, nodes):
        every = [nodes]
        while len(nodes):
            nodes = self.parents(nodes)
            every.append(nodes)
        return np.unique(np.concatenate(every))

    def fit(self, nodes, limit):
        """The longest leading part of `nodes`, with all it needs, that costs at most `limit` new samples."""
        cap = np.inf if self.s.vertices is None else self.s.vertices-int(self.active.sum())

        def fits(batch):
            return int((~self.known[batch]).sum()) <= limit and len(batch) <= cap

        best = self.closure(nodes)
        if fits(best):
            return best
        low, high, best = 0, len(nodes)-1, nodes[:0]
        while low < high:
            k = (low+high+1)//2
            batch = self.closure(nodes[:k])
            if fits(batch):
                low, best = k, batch
            else:
                high = k-1
        return best

    def grow(self, nodes, limit, light, tag="vertex"):
        """Add vertices in order of importance while they fit. Returns how many were added."""
        batch = self.fit(nodes, limit) if len(nodes) else nodes
        if not len(batch):
            return 0
        self.look(batch, light, tag)
        self.active[batch] = True
        while True:
            mid = self.tri[:, 1:].sum(1)//2
            go = (self.depth < self.deepest) & self.active[mid]
            if not go.any():
                return len(batch)
            (a, b, c), m = self.tri[go].T, mid[go]
            # Smooth light bends half as much after each split. A sharp edge keeps its full contrast.
            bend = np.maximum(np.abs(self.value[m]-(self.value[b]+self.value[c])/2), self.bend[go]/2)
            self.tri = np.concatenate([self.tri[~go], np.stack([m, a, b], 1), np.stack([m, c, a], 1)])
            self.depth = np.concatenate([self.depth[~go], self.depth[go]+1, self.depth[go]+1])
            self.bend = np.concatenate([self.bend[~go], bend, bend])

    def estimate(self):
        """Likely interpolation error in each triangle. A plain ramp has contrast but no bend and scores zero."""
        v, mid = self.value[self.tri], self.tri[:, 1:].sum(1)//2
        est = np.minimum(v.max(1)-v.min(1), 2*self.bend)
        seen = (self.depth < self.deepest) & self.known[mid]      # already sampled, but not yet a vertex
        est = np.maximum(est, np.where(seen, 2*np.abs(self.value[mid]-(v[:, 1]+v[:, 2])/2), 0))
        return np.where(est > 1e-9*self.peak, est, 0)             # rounding is not detail

    def coarse(self):
        """Split points of the largest triangles."""
        can = self.depth < self.deepest
        if not can.any():
            return np.empty(0, np.int64)
        return np.unique(self.tri[can & (self.depth == self.depth[can].min()), 1:].sum(1)//2)

    def refine(self, light, room, rng):
        """Spend what is left: best splits first, or the largest gaps when no detail is visible."""
        for turn in range(self.s.rounds):
            left, last = room(), turn == self.s.rounds-1
            can = self.depth < self.deepest
            mid = self.tri[can, 1:].sum(1)//2
            nodes, where = np.unique(mid, return_inverse=True)
            gain = np.bincount(where, self.estimate()[can]**self.s.power*.5**self.depth[can], len(nodes))
            if left < 1:                                          # reused samples cost nothing
                nodes, gain = nodes[self.known[nodes]], gain[self.known[nodes]]
            if not len(nodes):
                break
            if gain.max() > 0:
                pick = np.flatnonzero((gain > 0) & (gain >= (0 if last else self.s.cut)*gain.max()))
                done = self.grow(nodes[pick[np.argsort(-gain[pick], kind="stable")]], left, light)
            else:
                done = self.grow(rng.permutation(self.coarse()), left if last else min(left, max(64, left//4)), light)
            if not done:
                break
            self.rounds += 1

    # ---- reading ------------------------------------------------------------

    def cells(self, nodes):
        y, x = np.divmod(nodes, self.width)
        return np.minimum(y//self.step, self.s.base-1), np.minimum(x//self.step, self.s.base-1)

    def on_pilots(self, grid, nodes):
        """Bilinear lookup in an array with one entry per pilot."""
        cy, cx = self.cells(nodes)
        y, x = np.divmod(nodes, self.width)
        fy, fx = y/self.step-cy, x/self.step-cx
        return ((grid[cy, cx]*(1-fx)+grid[cy, cx+1]*fx)*(1-fy)+(grid[cy+1, cx]*(1-fx)+grid[cy+1, cx+1]*fx)*fy)

    def fill(self):
        """The mesh surface at every lattice node, as a square array."""
        shape = (self.width, self.width)
        out, active, step = self.value.reshape(shape).copy(), self.active.reshape(shape), self.step
        size = self.size
        even = np.add.outer(np.arange(size//step), np.arange(size//step)) % 2 == 0
        while step > 1:
            m = step//2
            lo, hi, mid, full = slice(0, size, step), slice(step, None, step), slice(m, None, step), slice(0, None, step)
            # Diagonals alternate between squares at every level, as they do in the mesh.
            guess = np.where(even, out[lo, lo]+out[hi, hi], out[lo, hi]+out[hi, lo])/2
            out[mid, mid] = np.where(active[mid, mid], out[mid, mid], guess)
            guess = (out[full, lo]+out[full, hi])/2
            out[full, mid] = np.where(active[full, mid], out[full, mid], guess)
            guess = (out[lo, full]+out[hi, full])/2
            out[mid, full] = np.where(active[mid, full], out[mid, full], guess)
            step = m
            even = np.add.outer(np.arange(size//step), np.arange(size//step)) % 2 == 0
        return out

    def frame(self, **info):
        nodes = np.flatnonzero(self.active)
        index = np.zeros(self.width**2, np.int64)
        index[nodes] = np.arange(len(nodes))
        fresh = self.fresh[nodes]
        info.update(triangles=len(self.tri), reused=int((~fresh).sum()), batches=self.rounds,
                    unused=int((self.fresh & ~self.active).sum()), finest=float(.5**(self.depth.max()/2)/self.s.base))
        return Frame(self.xy(nodes), index[self.tri], self.value[nodes], np.where(fresh, 0, -1), info)


# ---- edges and their motion --------------------------------------------------

@dataclass
class Edges:
    at: np.ndarray                                                # (n, 2) x, y
    normal: np.ndarray                                            # unit, towards brighter light
    jump: np.ndarray                                              # contrast nearby


def straddling(mesh):
    """Small triangles with a clear difference in light."""
    v = mesh.value[mesh.tri]
    top = mesh.value[mesh.active]
    return (mesh.depth >= 4) & (v.max(1)-v.min(1) > mesh.s.edge*(top.max()-top.min())+1e-9*mesh.peak)


def edges(mesh):
    """One averaged edge point per tile of a quarter pilot cell."""
    tri, grid = mesh.tri[straddling(mesh)], 4*mesh.s.base
    if not len(tri):
        return Edges(np.empty((0, 2)), np.empty((0, 2)), np.empty(0))
    v = mesh.value[tri]
    a, b, c = (mesh.xy(tri[:, k]) for k in range(3))
    p, q, dp, dq = b-a, c-a, v[:, 1]-v[:, 0], v[:, 2]-v[:, 0]
    slope = np.stack([dp*q[:, 1]-dq*p[:, 1], dq*p[:, 0]-dp*q[:, 0]], 1)    # the triangle area only scales it
    unit, at = slope/np.sqrt((slope**2).sum(1))[:, None], (a+b+c)/3
    order = np.argsort(v.min(1)-v.max(1), kind="stable")
    tile = np.minimum((at[order]*grid).astype(np.int64), grid-1)
    seed = order[np.sort(np.unique(tile[:, 1]*grid+tile[:, 0], return_index=True)[1])]
    near = ((at[seed, None]-at[None])**2).sum(-1) < (1.5/grid)**2
    near &= unit[seed]@unit.T > 0                                 # leaves out the far side of a thin shadow
    normal = near@unit
    length = np.sqrt((normal**2).sum(1))
    jump = np.where(near, v.max(1), -np.inf).max(1)-np.where(near, v.min(1), np.inf).min(1)
    good = length > 0
    return Edges((near@at/near.sum(1)[:, None])[good], normal[good]/length[good, None], jump[good])


def motion(now, before, reach):
    """Displacement of each edge point along its normal, and whether it was matched.

    The nearest older point must face the same way with similar contrast. A median over neighbours removes
    single wrong matches.
    """
    n = len(now.at)
    if not n or before is None or not len(before.at):
        return np.zeros((n, 2)), np.zeros(n, bool)
    gap = now.at[:, None]-before.at[None]
    far = np.sqrt((gap**2).sum(-1))
    ratio = now.jump[:, None]/before.jump[None]
    far = np.where((now.normal@before.normal.T > .7) & (ratio > .5) & (ratio < 2) & (far <= reach), far, np.inf)
    j = far.argmin(1)
    good = np.isfinite(far[np.arange(n), j])
    move = (gap[np.arange(n), j]*now.normal).sum(1)
    near = np.sqrt(((now.at[:, None]-now.at[None])**2).sum(-1))
    near = np.where((now.normal@now.normal.T > .7) & good[None], near, np.inf)
    who = np.argsort(near, 1, kind="stable")[:, :7]
    votes = np.where(np.isfinite(np.take_along_axis(near, who, 1)), move[who], np.nan)
    out = np.zeros(n)
    if good.any():
        out[good] = np.nanmedian(votes[good], 1)                  # a matched point always has its own vote
    return out[:, None]*now.normal, good


# ---- methods -----------------------------------------------------------------

# Probe spots inside a pilot cell in quarters, widest gaps first.
SPOTS = np.array([(2, 2), (0, 2), (2, 0), (1, 1), (3, 3), (1, 3), (3, 1), (2, 1), (2, 3), (1, 2), (3, 2),
                  (0, 1), (0, 3), (1, 0), (3, 0)])


class Adaptive:
    def __init__(self, mode="pilot", settings=Settings(), name=None, **changes):
        if mode not in ("pilot", "reuse", "history", "oracle"):
            raise ValueError(mode)
        self.mode, self.s = mode, replace(settings, **changes)
        self.name, self.privileged = name or f"adaptive_{mode}", mode == "oracle"
        s = self.s
        if s.base < 2 or s.levels < 2 or s.rounds < 1:
            raise ValueError("need base >= 2, levels >= 2 and rounds >= 1")

    def reset(self, info):
        s, self.budget = self.s, info.budget
        if (s.base+1)**2 > min(self.budget, s.vertices or self.budget):
            raise ValueError("the pilots alone exceed the budget")
        self.now = self.before = self.surface = self.old = None
        self.doubt = .25/s.base                                   # expected error of a predicted edge position
        self.tour = np.random.default_rng(s.seed).permutation(s.base**2)

    def step(self, frame, meter):
        mesh, rng = Mesh(self.s), np.random.default_rng([self.s.seed, frame])
        info = (self.adapt if self.mode in ("pilot", "reuse") else self.place)(mesh, frame, meter, rng)
        self.remember(mesh, frame)
        return mesh.frame(**info)

    # ---- placement from paid samples of this frame ----------------------------

    def adapt(self, mesh, frame, meter, rng):
        s = self.s

        def light(nodes, tag):
            return meter.query(mesh.xy(nodes), tag)

        def room():
            return meter.budget-meter.used

        mesh.start(light)
        voided = self.recheck(mesh, light, room, rng, frame) if self.mode == "reuse" else 0
        hits = self.probe(mesh, self.forecast(mesh), int(s.lead*self.budget), light, room, "lead")
        found = self.probe(mesh, self.patrol(mesh, frame), int(s.explore*self.budget), light, room, "explore")
        mesh.refine(light, room, rng)
        if self.mode == "reuse" and self.old is not None:         # what the vertex cap leaves over renews old samples
            stale = np.flatnonzero(mesh.active & ~mesh.fresh)
            stale = stale[np.argsort(self.old[2][stale], kind="stable")][:room()]
            if len(stale):
                mesh.value[stale] = light(stale, "refresh")
                mesh.fresh[stale] = True
        return dict(lead_hits=hits, explore_hits=found, voided_cells=voided)

    def probe(self, mesh, nodes, limit, light, room, tag):
        """Check single points. Those that contradict the pilots become the first vertices."""
        nodes = nodes[np.sort(np.unique(nodes, return_index=True)[1])]
        nodes = nodes[~mesh.known[nodes]][:max(0, min(limit, room()))]
        if not len(nodes):
            return 0
        mesh.look(nodes, light, tag)
        surprise = 2*np.abs(mesh.value[nodes]-mesh.on_pilots(mesh.pilot, nodes))
        hit = surprise > np.maximum(mesh.cell[mesh.cells(nodes)], 1e-9*mesh.peak)
        order = np.flatnonzero(hit)[np.argsort(-surprise[hit], kind="stable")]
        order = order[~mesh.active[nodes[order]]]
        mesh.grow(nodes[order], room()//4, light)
        return int(hit.sum())

    def forecast(self, mesh):
        """Points on both sides of where each known edge should be now, if the pilots do not show it."""
        e, grid = self.now, 4*self.s.base
        if e is None or not len(e.at) or self.s.lead <= 0:
            return np.empty(0, np.int64)
        there = e.at+self.move
        inside = ((there >= 0) & (there <= 1)).all(1)
        there, normal, jump = there[inside], e.normal[inside], e.jump[inside]
        node = np.rint(there*mesh.size).astype(np.int64)@(1, mesh.width)
        hidden = mesh.cell[mesh.cells(node)] < jump/2
        pair = np.stack([there-normal/grid, there+normal/grid], 1)[hidden].reshape(-1, 2)
        return np.rint(pair*grid).clip(0, grid).astype(np.int64)@(1, mesh.width)*(mesh.size//grid)

    def patrol(self, mesh, frame):
        """The next pilot cells of a fixed tour, at another spot on every lap. Cells that show detail are left out."""
        b, n = self.s.base, int(self.s.explore*self.budget)
        turn = frame*n+np.arange(n)
        y, x = np.divmod(self.tour[turn % b**2], b)
        spot = SPOTS[turn//b**2 % len(SPOTS)]*(mesh.step//4)
        quiet = mesh.cell[y, x] <= mesh.cell.max()/4
        return ((y*mesh.step+spot[:, 0])*mesh.width+x*mesh.step+spot[:, 1])[quiet]

    # ---- older samples --------------------------------------------------------

    def recheck(self, mesh, light, room, rng, frame):
        """Take over older samples in cells where nothing seems to have changed.

        Pilots measure slow changes in brightness, and older values are scaled to follow them. Paid rechecks
        beside old edges test the result. One failure voids the cell and its eight neighbours. A reused value
        is an estimate, so it is reported with age -1.
        """
        s, b = self.s, self.s.base
        if self.old is None:
            return 0
        pilot, value, stamp, beside = self.old
        ratio = np.where(pilot > 1e-6*mesh.peak, mesh.pilot/np.maximum(pilot, 1e-300), 1)
        broken = np.abs(mesh.pilot-pilot) > .2*np.maximum(np.abs(mesh.pilot), np.abs(pilot))
        bad = broken[:-1, :-1] | broken[:-1, 1:] | broken[1:, :-1] | broken[1:, 1:]

        def widen(mask):
            wide = np.pad(mask, 1)
            return np.any([wide[1+dy:b+1+dy, 1+dx:b+1+dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)], 0)

        nodes = rng.permutation(beside[~mesh.known[beside]])
        cy, cx = mesh.cells(nodes)
        fine = ~widen(bad)[cy, cx]
        nodes, cell = nodes[fine], (cy*b+cx)[fine]
        order = np.argsort(cell, kind="stable")
        ranked = cell[order]
        rank = np.empty(len(nodes), np.int64)
        rank[order] = np.arange(len(nodes))-np.searchsorted(ranked, ranked)
        limit = min(int(s.recheck_share*self.budget), room())
        nodes = nodes[np.argsort(rank, kind="stable")][:min(limit, int((rank < s.recheck).sum()))]
        mesh.look(nodes, light, "invalidation")
        wrong = np.abs(mesh.value[nodes]-value[nodes]*mesh.on_pilots(ratio, nodes)) > s.tolerance*mesh.peak
        bad[mesh.cells(nodes[wrong])] = True

        wide = widen(bad)
        kept = np.flatnonzero((stamp >= 0) & (frame-stamp <= s.max_age) & ~mesh.known)
        y, x = np.divmod(kept, mesh.width)
        ok = np.ones(len(kept), bool)
        for back_y in (0, 1):                                     # a node on a border belongs to both cells
            for back_x in (0, 1):
                ok &= ~wide[np.clip(y-back_y, 0, mesh.size-1)//mesh.step, np.clip(x-back_x, 0, mesh.size-1)//mesh.step]
        kept = kept[ok]
        mesh.value[kept] = value[kept]*mesh.on_pilots(ratio, kept)
        mesh.known[kept] = True
        return int(wide.sum())

    # ---- placement without paid samples of this frame ---------------------------

    def place(self, mesh, frame, meter, rng):
        """Grow the mesh on a stand-in for the current light, then query every vertex in one batch."""
        s = self.s
        stand_in = self.from_image(mesh, meter) if self.privileged else self.from_history(mesh)

        def light(nodes, tag):
            return stand_in(mesh.xy(nodes))

        def room():
            return self.budget-int(mesh.known.sum())

        mesh.start(light)
        if not self.privileged:
            mesh.grow(rng.permutation(mesh.coarse()), min(int(s.explore*self.budget), room()), light)
        mesh.refine(light, room, rng)
        nodes = np.flatnonzero(mesh.active)
        mesh.value[nodes] = meter.query(mesh.xy(nodes), "vertex")
        return dict(doubt=float(self.doubt))

    def from_image(self, mesh, meter):
        res = self.s.oracle_res
        image = meter.oracle(res)
        return lambda xy: bilinear(image, (xy*res-.5).clip(0, res-1))

    def from_history(self, mesh):
        """The last surface, moved with the nearest edge.

        The prediction is averaged over five positions within its recent error. Each copy of the edge attracts
        samples, so an uncertain edge gets a wider band and a well predicted one gets a fine line.
        """
        s, e, surface = self.s, self.now, self.surface
        if surface is None:
            return lambda xy: np.zeros(len(xy))
        if not len(e.at):
            return lambda xy: bilinear(surface, xy*mesh.size)
        there = e.at+self.move

        def stand_in(xy):
            who = np.concatenate([((part[:, None]-there[None])**2).sum(-1).argmin(1)
                                  for part in np.array_split(xy, len(xy)//4096+1)])
            back = xy-self.move[who]
            return np.mean([bilinear(surface, (back+k*s.hedge*self.doubt*e.normal[who]).clip(0, 1)*mesh.size)
                            for k in (-1, -.5, 0, .5, 1)], 0)
        return stand_in

    # ---- memory ---------------------------------------------------------------

    def remember(self, mesh, frame):
        if self.mode == "oracle":
            return
        self.before, self.now = self.now, edges(mesh)
        if self.mode == "history":
            self.surface = mesh.fill()
            if self.before is not None and len(self.before.at):
                forecast = Edges(self.before.at+self.move, self.before.normal, self.before.jump)
                off, good = motion(self.now, forecast, self.s.reach)
                if good.any():
                    seen = float(np.quantile(np.sqrt((off[good]**2).sum(1)), .75))
                    self.doubt = float(np.clip(max(seen, self.doubt/2), 1/mesh.size, .5/self.s.base))
        self.move, _ = motion(self.now, self.before if self.s.predict else None, self.s.reach)
        if self.mode == "reuse":
            stamp = np.where(mesh.fresh, frame, self.old[2] if self.old else -1)
            stamp[~(mesh.active | mesh.fresh)] = -1
            beside = np.unique(mesh.tri[straddling(mesh)])
            self.old = mesh.pilot, mesh.value, stamp, beside


def bilinear(image, at):
    """Lookup at (x, y) in units of array entries, inside the array."""
    i = np.minimum(at.astype(np.int64), len(image)-2)
    f = at-i
    x, y, fx, fy = i[:, 0], i[:, 1], f[:, 0], f[:, 1]
    return ((image[y, x]*(1-fx)+image[y, x+1]*fx)*(1-fy)+(image[y+1, x]*(1-fx)+image[y+1, x+1]*fx)*fy)


# ---- settings and the list for run.py -------------------------------------------

DEFAULTS = {"pilot": Settings(), "reuse": Settings(vertices=2304), "history": Settings(), "oracle": Settings()}


def grid(mode):
    """Twelve settings for every tuned method, as the sliding methods get."""
    options = {
        "pilot": dict(base=(12, 16, 24), power=(1., 2.), explore=(.02, .08)),
        "reuse": dict(base=(16, 24), tolerance=(.003, .01, .03), max_age=(8, 24)),
        "history": dict(base=(16, 24), power=(1., 2.), hedge=(.5, 1., 2.)),
        "oracle": dict(base=(12, 16, 24), power=(1., 2.), levels=(4, 5)),
    }[mode]
    return [replace(DEFAULTS[mode], **dict(zip(options, values))) for values in itertools.product(*options.values())]


def variants(settings):
    """Four tuned methods, then ablations that inherit the setting of the method they are taken from."""
    return [Adaptive(mode, settings[mode]) for mode in DEFAULTS]+[
        Adaptive("pilot", settings["pilot"], "adaptive_pilot_nolead", lead=0.),
        Adaptive("history", settings["history"], "adaptive_history_still", predict=False),
        Adaptive("reuse", settings["reuse"], "adaptive_reuse_unlimited", vertices=None)]


def code_hash():
    digest = hashlib.sha256()
    for path in (__file__, bench.__file__):
        digest.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def make_methods():
    """New instances with the settings chosen on the dev split. Refuses to run without them."""
    if not TUNED.exists():
        raise SystemExit("no adaptive_tuned.json; run tune_adaptive.py tune and choose first")
    data = json.loads(TUNED.read_text(encoding="utf-8"))
    if data["code"] != code_hash():
        raise SystemExit("adaptive_tuned.json comes from other code; tune again")
    return variants({mode: Settings(**entry["settings"]) for mode, entry in data["methods"].items()})

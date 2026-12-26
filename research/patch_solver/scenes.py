"""Random training rooms, the project's test rooms, and their fixed ray lists."""
import random
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import resolution as res                                        # noqa: E402
from layouts import LAYOUTS, LayoutScene, configure, geometry   # noqa: E402
from rooms import Room                                          # noqa: E402
from temporal import emitter                                    # noqa: E402

MAX_BOXES = 12
TEST_LAYOUTS = ("simple", "gallery", "doorway")


def _cells(box):
    return tuple(slice(a, b) for a, b in zip(*box))


def _connected(solid):
    air = np.argwhere(~solid)
    seen = np.zeros_like(solid)
    seen[tuple(air[0])] = True
    todo = deque([tuple(air[0])])
    count = 0
    while todo:
        p = todo.popleft()
        count += 1
        for axis in range(3):
            for s in (-1, 1):
                q = list(p)
                q[axis] += s
                q = tuple(q)
                if 0 <= q[axis] < 9 and not solid[q] and not seen[q]:
                    seen[q] = True
                    todo.append(q)
    return count == len(air)


def partition(rng):
    """A full wall with one opening. z=4, the test doorway's plane, is never used."""
    axis = rng.choice((0, 2))
    at = rng.choice([v for v in range(2, 7) if axis == 0 or v != 4])
    width = rng.randint(1, 4)
    a = rng.randint(0, 9-width)
    top = rng.randint(3, 7)
    def slab(lo, hi, y0, y1):
        l, h = [0, y0, 0], [0, y1, 0]
        l[axis], h[axis] = at, at+1
        l[2-axis], h[2-axis] = lo, hi
        return tuple(l), tuple(h)
    parts = [slab(a, a+width, top, 8)]
    if a:
        parts.append(slab(0, a, 0, 8))
    if a+width < 9:
        parts.append(slab(a+width, 9, 0, 8))
    return parts


def random_layout(seed):
    """Plinths and zero to two partitions. The ceiling layer always stays free."""
    rng = random.Random(seed)
    while True:
        boxes, solid = [], np.zeros((9, 9, 9), dtype=bool)
        walls = [b for _ in range(rng.choice((0, 1, 1, 1, 2))) for b in partition(rng)]
        plinths = []
        for _ in range(rng.randint(0 if walls else 1, 4)):
            w, h, d = rng.randint(1, 4), rng.randint(1, 7), rng.randint(1, 4)
            x, z = rng.randint(0, 9-w), rng.randint(0, 9-d)
            plinths.append(((x, 0, z), (x+w, h, z+d)))
        for box in walls+plinths:
            if not solid[_cells(box)].any():
                solid[_cells(box)] = True
                boxes.append(box)
        # Two crossing walls lose a slab each. Those are still valid rooms.
        if not boxes or len(boxes) > MAX_BOXES or not _connected(solid):
            continue
        if any(sorted(boxes) == sorted(LAYOUTS[k]) for k in LAYOUTS):
            continue
        return boxes


def compile_random():
    code = f"#define BOX_COUNT {MAX_BOXES}\n"+(res.ROOT/"classic.cu").read_text()+"\n"+(res.ROOT/"refine.cu").read_text()
    res.kernels = {k: torch.cuda._compile_kernel(code, k) for k in ("links", "gather_light")}


class RandomScene(res.Scene):
    """Same material and lamp construction as LayoutScene, any box list."""
    def __init__(self, seed, boxes):
        rng = random.Random(seed+5)
        r = Room(9, seed, "cuda")
        rho, e = r.material(seed+1000, bright=rng.random() < .7)
        lamp = r.pos[e[:, 0] > 0]
        low = lamp.amin(0)-torch.tensor([.5, 0., .5], device="cuda")/9
        span = 2*(lamp.mean(0)-low)
        power, eye = e.amax(0), torch.tensor([.5, .56, -1.05], device="cuda")
        colors = torch.zeros(7, 3, device="cuda")
        for face in range(7):
            colors[face] = rho[r.face == face][0]
        self.seed, self.boxes = seed, boxes
        self.room = geometry(boxes)
        self.faces, self.lut = self.room.face, self.room.lut
        # Zero-size boxes never satisfy far > near.
        pad = boxes+[((20, 20, 20), (20, 20, 20))]*(MAX_BOXES-len(boxes))
        bounds = torch.tensor(pad, dtype=torch.float32, device="cuda").reshape(-1, 3)/9
        self.scene = torch.cat([bounds[:2], torch.stack([low, span, power, eye]), bounds[2:]])
        colors = torch.cat([colors[:6], colors[6:7].expand(6*len(boxes), 3)])
        self.rho = colors[self.faces.long()]
        self.lamp = emitter

    def rays(self, factor, spp=4096):
        return ray_list(self, factor, spp)


def ray_list(scene, factor, spp=4096):
    p = scene.room.count*factor**2
    hits = torch.empty(p, spp, device="cuda", dtype=torch.int32)
    missed = torch.zeros(1, device="cuda", dtype=torch.int32)
    res.launch(res.kernels["links"], p, scene.room.pos, scene.room.normal, scene.faces.int(),
               scene.lut.int(), scene.scene, res.sobol[:spp].contiguous(), hits, missed,
               factor, spp, scene.seed)
    assert missed.item() <= max(30, 1e-5*hits.numel())
    return hits


def dense(hits):
    n = len(hits)
    f = torch.zeros(n, n+1, device="cuda")
    f.scatter_add_(1, hits.long()+1, torch.ones_like(hits, dtype=torch.float))
    return torch.nn.functional.normalize(f[:, 1:], p=1, dim=1)


def topology(room, group=3):
    """Parent cells (one 9x9 wall cell), their in-plane neighbours and 3x3 groups."""
    lut, face = room.lut.long().cpu().numpy(), room.face.cpu().numpy()
    n = room.count
    where = np.zeros((n, 2), dtype=int)
    for f, a, b in np.argwhere(lut >= 0):
        where[lut[f, a, b]] = a, b
    near = np.tile(np.arange(n)[:, None], (1, 4))
    ids, groups = {}, np.zeros(n, dtype=int)
    for i in range(n):
        a, b = where[i]
        for j, (u, v) in enumerate(((a-1, b), (a+1, b), (a, b-1), (a, b+1))):
            if 0 <= u < 9 and 0 <= v < 9 and lut[face[i], u, v] >= 0:
                near[i, j] = lut[face[i], u, v]
        groups[i] = ids.setdefault((face[i], a//group, b//group), len(ids))
    gpu = lambda x: torch.as_tensor(x, device="cuda")
    return SimpleNamespace(parents=n, near=gpu(near), group=gpu(groups), groups=len(ids))

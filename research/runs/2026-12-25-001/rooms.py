"""Diffuse transport in a closed unit cube with a floor-standing box.

All square patches have equal area. F[i,j] estimates the probability that
a cosine-weighted ray leaving patch i first hits patch j.
"""
import random

import torch


class Room:
    def __init__(self, n, seed, device):
        rng = random.Random(seed)
        self.n, self.device = n, device
        w, h = n // 3, n // 2
        x, z = (rng.randint(1, n - w - 1) for _ in range(2))
        self.lo = torch.tensor([x, 0, z], device=device) / n
        self.hi = torch.tensor([x+w, h, z+w], device=device) / n
        # Face indices 0..5 for room, 6..11 for box. Even is the low plane.
        lut = torch.full((12, n, n), -1, dtype=torch.long)
        pos, normal, faces = [], [], []
        for face in range(12):
            if face == 8:  # underside of the box
                continue
            axis = (face % 6) // 2
            u, v = (axis + 1) % 3, (axis + 2) % 3
            start, size = ([0]*3, [n]*3) if face < 6 else ([x, 0, z], [w, h, w])
            for a in range(start[u], start[u] + size[u]):
                for b in range(start[v], start[v] + size[v]):
                    if face == 2 and z <= a < z+w and x <= b < x+w:
                        continue  # hidden footprint
                    p, d = [0.]*3, [0.]*3
                    p[axis] = start[axis] + (face % 2) * size[axis]
                    p[u], p[v] = a + .5, b + .5
                    d[axis] = (1 - 2*(face % 2)) * (1 if face < 6 else -1)
                    lut[face, a, b] = len(pos)
                    pos.append(p)
                    normal.append(d)
                    faces.append(face)
        self.lut = lut.to(device)
        self.pos = torch.tensor(pos, device=device) / n
        self.normal = torch.tensor(normal, device=device)
        self.face = torch.tensor(faces, device=device)
        self.count = len(pos)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def trace(self, o, d):
        """Return the nearest patch using ray/box slab intersections."""
        d = torch.where(d.abs() < 1e-10, 1e-10, d)
        wall_t, wall_axis = (((d > 0).float() - o) / d).min(-1)
        t0, t1 = (self.lo - o) / d, (self.hi - o) / d
        near, box_axis = torch.minimum(t0, t1).max(-1)
        far = torch.maximum(t0, t1).amin(-1)
        box = (near > 0) & (near < wall_t) & (far > near)
        axis = torch.where(box, box_axis, wall_axis)
        high = (d.gather(-1, axis[..., None]).squeeze(-1) > 0) ^ box
        face = 6 * box.long() + 2 * axis + high.long()
        hit = o + torch.where(box, near, wall_t)[..., None] * d
        cell = (hit * self.n).long().clamp(0, self.n - 1)
        a = cell.gather(-1, ((axis + 1) % 3)[..., None]).squeeze(-1)
        b = cell.gather(-1, ((axis + 2) % 3)[..., None]).squeeze(-1)
        return self.lut[face, a, b]

    def transport(self, spp):
        counts = torch.zeros(self.count, self.count + 1, device=self.device)
        normal = self.normal[:, None]
        for start in range(0, spp, 256):
            size = (self.count, min(spp-start, 256), 3)
            jitter = torch.rand(size, device=self.device, generator=self.gen) - .5
            o = self.pos[:, None] + jitter * (1-normal.abs()) / self.n + 1e-6 * normal
            # Normal plus a uniform sphere direction gives a cosine hemisphere.
            sphere = torch.randn(size, device=self.device, generator=self.gen)
            d = normal + torch.nn.functional.normalize(sphere, dim=-1)
            hits = self.trace(o, d)
            counts.scatter_add_(1, hits + 1, torch.ones_like(hits, dtype=torch.float))
        # Very rare edge ambiguities hit an excluded cell. Renormalize valid rays.
        if counts[:, 0].max().item() > max(1, .001*spp):
            raise RuntimeError("Too many rays hit a missing patch")
        return torch.nn.functional.normalize(counts[:, 1:], p=1, dim=1)

    def material(self, seed, bright=False):
        rng = random.Random(seed)
        base = rng.uniform(.89, .96) if bright else rng.uniform(.45, .88)
        colors = [[base*rng.uniform(.85, 1.)]*3 for _ in range(7)]
        colors[0] = [base, base*.36, base*.22]
        colors[1] = [base*.23, base*.72, base]
        rho = torch.tensor(colors, device=self.device)[self.face.clamp_max(6)]
        e = torch.zeros_like(rho)
        width = max(1, self.n // 3)
        x, z = (rng.randint(0, self.n-width) for _ in range(2))
        lamp = self.lut[3, z:z+width, x:x+width]
        e[lamp] = torch.tensor([9., 8., 6.5], device=self.device)
        return rho, e

    def camera(self, pixels=384):
        # Cutaway view. The front wall participates in transport.
        axis = (torch.arange(pixels, device=self.device) + .5) / pixels
        y, x = torch.meshgrid(1-axis, axis, indexing="ij")
        o = torch.stack([x, y, torch.full_like(x, 1e-6)], -1)
        d = o - torch.tensor([.5, .56, -1.05], device=self.device)
        return self.trace(o, d)

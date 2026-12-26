"""Direct light, view integration and a volumetric path tracer on the same interpolated medium. UNTESTED.

The path tracer reads the same baked direct fluence as the diffusion source. Its difference to FLD is therefore the
error of the diffusion model and grid, not of the direct light.
"""
import math

import torch
import torch.nn.functional as F

from fld import H, SHAPE
from scenes import SIZE, centers

SOFT = .1                   # lamp radius, m
PIXELS = (2*SHAPE[1], 2*SHAPE[2])


def sample(field, p):
    """Trilinear lookup of a (1, 1, X, Y, Z) field at points (..., 3) in meters, clamped at the walls."""
    size = torch.tensor(SIZE, device=p.device, dtype=p.dtype)
    g = (2*p/size-1).flip(-1).reshape(1, 1, 1, -1, 3)
    return F.grid_sample(field, g, padding_mode="border", align_corners=False).view(p.shape[:-1])


def direct(st, lamps, steps=48):
    """Unscattered fluence at cell centers, summed over the lamps."""
    x = centers(st.device)
    out = torch.zeros(SHAPE, device=st.device)
    s = (torch.arange(steps, device=st.device)+.5)/steps
    for lamp in lamps:
        d = torch.tensor(lamp["p"], device=st.device, dtype=torch.float32)-x
        r = d.norm(dim=-1)
        tau = torch.zeros_like(r)
        for u in s:
            tau += sample(st, x+u*d)
        e = lamp["power"]/(4*math.pi*(r*r+SOFT**2))*torch.exp(-tau*r/steps)
        if "axis" in lamp:
            c = -(d@torch.tensor(lamp["axis"], device=st.device, dtype=torch.float32))/r.clamp_min(1e-6)
            lo, hi = lamp["cone"]
            w = ((c-lo)/(hi-lo)).clamp(0, 1)
            e = e*w*w*(3-2*w)
        out += e
    return out[None, None]


def pixel_points(device):
    ny, nz = PIXELS
    y = (torch.arange(ny, device=device)+.5)*SIZE[1]/ny
    z = (torch.arange(nz, device=device)+.5)*SIZE[2]/nz
    return torch.stack(torch.meshgrid(y, z, indexing="ij"), -1)


def view(st, albedo, *fluences, step=H/2):
    """Radiance scattered toward an orthographic camera at x = 0, one image per fluence field."""
    yz = pixel_points(st.device)
    n = round(SIZE[0]/step)
    images = [torch.zeros(PIXELS, device=st.device) for _ in fluences]
    through = torch.ones(PIXELS, device=st.device)
    for i in range(n):
        p = torch.cat((torch.full_like(yz[..., :1], (i+.5)*step), yz), -1)
        hit = -torch.expm1(-sample(st, p)*step)
        for image, phi in zip(images, fluences):
            image += through*hit*albedo*sample(phi, p)/(4*math.pi)
        through = through*(1-hit)
    return images


@torch.no_grad()
def path_trace(st, albedo, un, spp, seed, batch=2**21, limit=4000):
    """Delta tracking with isotropic scattering in a black box. Returns single and multiple images."""
    device = st.device
    gen = torch.Generator(device).manual_seed(seed)
    yz = pixel_points(device).reshape(-1, 2)
    size = torch.tensor(SIZE, device=device)
    major = st.max().item()
    pixels = len(yz)
    sums = torch.zeros(2, pixels, dtype=torch.float64, device=device)
    left = spp
    while left:
        k = min(left, max(1, batch//pixels))
        left -= k
        ids = torch.arange(pixels, device=device).repeat(k)
        p = torch.cat((torch.zeros(len(ids), 1, device=device), yz[ids]), 1)
        d = torch.zeros_like(p)
        d[:, 0] = 1
        weight = torch.ones(len(ids), device=device)
        order = torch.zeros(len(ids), dtype=torch.long, device=device)
        for _ in range(limit):
            u = torch.rand(len(ids), 4, device=device, generator=gen)
            p = p-torch.log1p(-u[:, :1])/major*d
            keep = ((p >= 0) & (p <= size)).all(1)
            ids, p, d, weight, order, u = (v[keep] for v in (ids, p, d, weight, order, u))
            if not len(ids):
                break
            hit = u[:, 1]*major < sample(st, p)
            order = order+hit
            weight = torch.where(hit, weight*albedo, weight)
            gain = hit*weight*sample(un, p)/(4*math.pi)
            sums.view(-1).index_add_(0, ids+pixels*(order > 1), gain.double())
            z = 2*u[:, 2]-1
            a, r = 2*math.pi*u[:, 3], (1-z*z).clamp_min(0).sqrt()
            d = torch.where(hit[:, None], torch.stack((r*a.cos(), r*a.sin(), z), 1), d)
            # Roulette once a path is weak. Survivors are doubled.
            weak = hit & (weight < .2)
            dead = weak & (torch.rand(len(ids), device=device, generator=gen) < .5)
            weight = torch.where(weak, 2*weight, weight)
            keep = ~dead
            ids, p, d, weight, order = (v[keep] for v in (ids, p, d, weight, order))
        else:
            raise RuntimeError(f"{len(ids)} paths still alive after {limit} steps")
    return (sums/spp).float().view(2, *PIXELS)

"""Turns raw path samples into a weighted screened Poisson problem.

Weights come from the same noisy samples being reconstructed. The reference is
never an argument here, so it cannot leak into the weights or the energy.
"""
import numpy as np

from native import gbuffer, sample


def box(v, r):
    """Mean over a (2r+1)^2 window, clipped at the border."""
    if not r:
        return v
    def blur(m):
        c = np.cumsum(np.pad(m.astype(np.float64), ((r+1, r), (0, 0))), 0)
        return c[2*r+1:]-c[:-2*r-1]
    one = np.ones_like(v)
    f = lambda m: blur(blur(m).T).T
    return f(v)/f(one)


def problem(tally, spp, radius=2, floor=1e-3, weighting="variance"):
    """tally: per-pixel sums from native.sample with gradients on."""
    t = tally.astype(np.float64)
    h, w = t.shape[:2]
    f, f2, d, d2 = t[..., :3]/spp, t[..., 3]/spp, t[..., 4:16].reshape(h, w, 4, 3), t[..., 16:]
    P, vp = f, (f2-(f*f).sum(-1)).clip(0)/(spp-1)/3
    G, V = [], []
    for ax, j in ((1, 0), (0, 2)):
        # Pixel p supplies f(q)-f(p); its neighbour q supplies the opposite sign.
        s, s2 = d[:, :, j].copy(), d2[..., j].copy()
        near, far = (slice(None, -1), slice(1, None))
        a = (slice(None), near) if ax == 1 else (near, slice(None))
        b = (slice(None), far) if ax == 1 else (far, slice(None))
        s[a] -= d[:, :, j+1][b]
        s2[a] += d2[..., j+1][b]
        n = 2*spp
        g = s/n
        v = (s2/n-(g*g).sum(-1)).clip(0)/(n-1)/3
        edge = (slice(None), -1) if ax == 1 else (-1, slice(None))
        g[edge] = 0
        # The last line has no edge. Copy its neighbour so smoothing does not see a zero.
        v[edge] = v[(slice(None), -2) if ax == 1 else (-2, slice(None))]
        G.append(g)
        V.append(v)
    if weighting == "variance":
        vp, V = box(vp, radius), [box(v, min(radius, 1)) for v in V]
        eps = floor*vp.mean()
        a, wx, wy = 1/(vp+eps), 1/(V[0]+eps), 1/(V[1]+eps)
        scale = 1/a.mean()
        a, wx, wy = a*scale, wx*scale, wy*scale
    else:                                  # the usual fixed alpha = 0.2
        a, wx, wy = np.full((h, w), .04), np.ones((h, w)), np.ones((h, w))
    wx[:, -1], wy[-1] = 0, 0
    keys = ("P", "Gx", "Gy", "a", "wx", "wy")
    return {k: np.ascontiguousarray(v, np.float32) for k, v in zip(keys, (P, *G, a, wx, wy))}


def capture(scene, w, h, spp, seed, **kw):
    pos, nrm, alb, emit = gbuffer(scene, w, h)
    p = problem(sample(scene, pos, nrm, spp, seed, True), spp, **kw)
    return p, dict(pos=pos, nrm=nrm, albedo=alb, emit=emit)


def image(light, g):
    return light*g["albedo"]+g["emit"]


def error(light, ref, g):
    """Relative RMS error of the shaded image, in percent. Lamps are excluded."""
    a = g["albedo"]
    return 100*float(np.sqrt((((light-ref)*a)**2).sum()/((ref*a)**2).sum()))

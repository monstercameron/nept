"""Independent check of a claimed path. Shares no code with the solvers.

Fires one ray from the receiver toward the claimed first vertex, finds each first hit against every
surface by marching and bisection, applies the vector law of reflection or Snell's law, and measures
how far the final ray passes from the light. It knows nothing about constraints, energies or branches,
so occlusion, a wrong medium or a wrong branch all show up as a miss.
"""
import numpy as np

from scenes import HALF, K, SCENES


def height(s, x, y):
    kx, ky, ph, a = s[3:3 + K], s[3 + K:3 + 2 * K], s[3 + 2 * K:3 + 3 * K], s[3 + 3 * K:]
    q = np.multiply.outer(x, kx) + np.multiply.outer(y, ky) + ph
    return s[0] + .5 * s[1] * (x * x + y * y) + s[2] * (np.sin(q) @ a)


def normal(s, x, y):
    kx, ky, ph, a = s[3:3 + K], s[3 + K:3 + 2 * K], s[3 + 2 * K:3 + 3 * K], s[3 + 3 * K:]
    c = s[2] * a * np.cos(kx * x + ky * y + ph)
    n = np.array([-s[1] * x - c @ kx, -s[1] * y - c @ ky, 1.])
    return n / np.linalg.norm(n)


def first_hit(surfs, o, d, last, limit, step=.004):
    """Nearest crossing of any sheet along the ray, skipping the surface point just left."""
    best = (np.inf, -1)
    t = np.arange(1e-4, limit + step, step)
    for i, s in enumerate(surfs):
        P = o + t[:, None] * d
        f = P[:, 2] - height(s, P[:, 0], P[:, 1])
        for j in np.nonzero(np.sign(f[:-1]) != np.sign(f[1:]))[0]:
            a, b, fa = t[j], t[j + 1], f[j]
            if i == last and j == 0 and abs(f[0]) < 1e-9:
                continue
            for _ in range(60):
                m = .5 * (a + b)
                q = o + m * d
                fm = q[2] - height(s, q[0], q[1])
                if np.sign(fm) == np.sign(fa):
                    a = m
                else:
                    b = m
            q = o + a * d
            if np.abs(q[:2]).max() <= HALF and a > 1e-3:
                best = min(best, (a, i))
                break
    return best


def trace(name, surfs, D, L, x1):
    """Returns (miss distance at the light, per-vertex incidence-law errors, reason)."""
    sc = SCENES[name]
    p1 = np.array([x1[0], x1[1], height(surfs[sc["surf"][0]], x1[0], x1[1])])
    o, d, last = D.copy(), (p1 - D) / np.linalg.norm(p1 - D), -1
    for i, (want, refl) in enumerate(zip(sc["surf"], sc["refl"])):
        t, hit = first_hit(surfs, o, d, last, 12)
        if hit != want:
            return np.inf, f"vertex {i}: hit {hit}, expected {want}"
        o = o + t * d
        n = normal(surfs[hit], o[0], o[1])
        if refl:
            d = d - 2 * (d @ n) * n
        else:
            n = -n if d @ n > 0 else n
            tangential = (d - (d @ n) * n) * sc["n"][i] / sc["n"][i + 1]  # Snell: n1 sin1 = n2 sin2
            s2 = tangential @ tangential
            if s2 >= 1:
                return np.inf, f"vertex {i}: total internal reflection"
            d = tangential - np.sqrt(1 - s2) * n
        last = hit
    t = (L - o) @ d
    if t <= 0:
        return np.inf, "light is behind the last vertex"
    free, hit = first_hit(surfs, o, d, last, t)
    if free < t - 1e-6:
        return np.inf, f"last segment blocked by {hit}"
    return np.linalg.norm(o + t * d - L), "ok"

"""Robust screened reconstruction on the CPU: objective, solvers, optimality bound.

Residuals are RGB vectors, scaled by their weight: s = sqrt(w) |r|. One loss
covers the whole study, the pseudo-Huber function

    H(s) = d sqrt(s^2 + d^2) - d^2

It behaves like s^2/2 for s << d (the earlier L2 study) and like d s for s >> d
(L1). As d -> 0, H/d is exactly the L1 loss of the published solvers.
The multigrid work is done by the C++ solver of the parent study.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import native                                                     # noqa: E402

V22 = dict(pre=2, post=2, mix=0., scale=.5)                       # tuned in the parent study
KEYS = ("P", "Gx", "Gy", "a", "wx", "wy")


def pack(**v):
    return {k: np.ascontiguousarray(x, np.float32) for k, x in v.items()}


def diff(x):
    """Forward differences. The last column or row has no edge and stays zero."""
    dx, dy = np.zeros_like(x), np.zeros_like(x)
    dx[:, :-1], dy[:-1] = x[:, 1:]-x[:, :-1], x[1:]-x[:-1]
    return dx, dy


def diff_t(yx, yy):
    """Transpose of diff."""
    q = np.zeros_like(yx)
    q[:, :-1] -= yx[:, :-1]
    q[:, 1:] += yx[:, :-1]
    q[:-1] -= yy[:-1]
    q[1:] += yy[:-1]
    return q


def terms(p, x):
    """(weight, residual) of every term in double precision. H is reprojected history."""
    x = x.astype(np.float64)
    dx, dy = diff(x)
    out = [(p["a"], x-p["P"]), (p["wx"], dx-p["Gx"]), (p["wy"], dy-p["Gy"])]
    if "H" in p:
        out.append((p["b"], x-p["H"]))
    return [(w.astype(np.float64), r) for w, r in out]


def energy(p, x, delta):
    """Pseudo-Huber energy. delta=0 gives the L1 energy, delta=None the L2 energy."""
    s2 = [w*(r*r).sum(-1) for w, r in terms(p, x)]
    if delta is None:
        return .5*sum(s.sum() for s in s2)
    if delta == 0:
        return sum(np.sqrt(s).sum() for s in s2)
    return sum((delta*s/(np.sqrt(s+delta**2)+delta)).sum() for s in s2)     # H without cancellation


def reweight(p, x, delta):
    """The quadratic that touches the pseudo-Huber energy at x and lies above it."""
    f = lambda w, r: w if delta is None else w*delta/np.sqrt(w*(r*r).sum(-1)+delta**2)
    t = [f(w, r) for w, r in terms(p, x)]
    a, P = t[0], p["P"]
    if "H" in p:                                                  # merge both data terms into one
        a = t[0]+t[3]
        P = (t[0][..., None]*p["P"]+t[3][..., None]*p["H"])/a[..., None]
    return pack(P=P, Gx=p["Gx"], Gy=p["Gy"], a=a, wx=t[1], wy=t[2])


def irls(p, plan, x=None, cfg=None, trail=None):
    """plan: (steps, delta) pairs. Each pair rebuilds the weights, then runs that many cycles."""
    cfg = cfg or native.config(**V22)
    x = p["P"] if x is None else x
    for steps, delta in plan:
        x = native.solve(reweight(p, x, delta), x, steps, cfg)["x"]
        if trail is not None:
            trail.append(x)
    return x


def shrink(v, t):
    n = np.sqrt((v*v).sum(-1, keepdims=True))
    return v*np.maximum(0, 1-t/np.maximum(n, 1e-30))


def admm(p, outers, steps, kappa, first=2, cfg=None):
    """L1 by operator splitting. Every inner solve has the L2 weights, so the hierarchy is built once.

    kappa is the shrinkage threshold in units of s.
    """
    assert "H" not in p
    cfg = cfg or native.config(**V22)
    x = native.solve(p, p["P"], first, cfg)["x"]
    d = [np.zeros(p["P"].shape) for _ in range(3)]
    for _ in range(outers):
        shift = []
        for i, (w, r) in enumerate(terms(p, x)):
            on = (w > 0)[..., None]
            z = shrink(r+d[i], kappa/np.sqrt(np.maximum(w, 1e-30))[..., None])*on
            d[i] = (d[i]+r-z)*on
            shift.append(z-d[i])
        q = pack(P=p["P"]+shift[0], Gx=p["Gx"]+shift[1], Gy=p["Gy"]+shift[2], a=p["a"], wx=p["wx"], wy=p["wy"])
        x = native.solve(q, x, steps, cfg)["x"]
    return x


def pdhg(p, iters, omega, x=None):
    """L1 by the Chambolle-Pock method with Pock-Chambolle diagonal step sizes."""
    assert "H" not in p
    p = {k: p[k].astype(np.float64) for k in KEYS}
    ra, rx, ry = (np.sqrt(p[k])[..., None] for k in ("a", "wx", "wy"))
    tau = 1/(omega*(ra+incident(rx, ry)))
    x = p["P"].copy() if x is None else x.astype(np.float64)
    bar, yx, yy = x, np.zeros_like(x), np.zeros_like(x)
    ball = lambda v: v/np.maximum(1, np.sqrt((v*v).sum(-1, keepdims=True)))
    for _ in range(iters):
        dx, dy = diff(bar)
        yx = ball(yx+omega/2*(dx-p["Gx"]))*(rx > 0)
        yy = ball(yy+omega/2*(dy-p["Gy"]))*(ry > 0)
        new = p["P"]+shrink(x-tau*diff_t(rx*yx, ry*yy)-p["P"], tau*ra)
        bar, x = 2*new-x, new
    return x.astype(np.float32)


def incident(rx, ry):
    """Sum over the edges that touch each pixel."""
    s = rx+ry
    s[:, 1:] += rx[:, :-1]
    s[1:] += ry[:-1]
    return s


def lower_bound(p, x, delta):
    """A value no image can beat, from the dual problem. energy - lower_bound bounds the error of x.

    Any edge field y gives the bound  <y, DP-G> - sum H*(|y|/sqrt w) - sum H*(|D'y|/sqrt a),
    with H*(t) = d^2 - d sqrt(d^2 - t^2) on t <= d. y is read off x, then scaled to be feasible.
    """
    assert "H" not in p and delta
    (a, _), (wx, ex), (wy, ey) = terms(p, x)
    y = [w[..., None]*e*(delta/np.sqrt(w*(e*e).sum(-1)+delta**2))[..., None] for w, e in ((wx, ex), (wy, ey))]
    q = diff_t(*y)
    norm = lambda v, w: np.where(w > 0, np.sqrt((v*v).sum(-1)/np.maximum(w, 1e-30)), 0.)
    n = norm(y[0], wx), norm(y[1], wy), norm(q, a)
    scale = min(1., delta/max(n[2].max(), 1e-30))
    conj = lambda t: (t*t*delta/(delta+np.sqrt(np.maximum(delta**2-t*t, 0)))).sum()
    dx, dy = diff(p["P"].astype(np.float64))
    return scale*((y[0]*(dx-p["Gx"])).sum()+(y[1]*(dy-p["Gy"])).sum())-sum(conj(scale*t) for t in n)


def optimum(p, delta, unit, outers=40, steps=3):
    """Slow, careful minimizer: large delta first, then `outers` refinements at the target."""
    path, d = [(6, None)], 4*unit
    while d > 2*delta:
        path.append((steps, d))
        d /= 2
    return irls(p, path+[(steps, delta)]*outers)

"""Problems and measurements. Synthetic and rendered data are kept apart by name.

Synthetic cases start with "syn_". Methods only ever see the sampled problem;
references are returned separately and used for scoring.
"""
import numpy as np

import robust                                                     # sets the import path
import native
from bench import scene as parent_scene
from data import box, problem
from scenes import TEST, make

FLOOR = 1e-3                                                      # variance floor used by data.problem


def nook():
    """A tiny lamp right above a shade. All light bounces off one small bright spot, so rare paths matter most."""
    walls = [[.7, .35, .25], [.3, .55, .7], [.65]*3, [.85]*3, [.8]*3, [.75]*3]
    boxes = [([.38, .9, .43], [.62, .92, .67], [.85]*3, 0), ([.15, 0, .55], [.4, .45, .8], [.7, .6, .4], 0),
             ([.6, 0, .4], [.8, .25, .6], [.4, .6, .8], 0)]
    return make(walls, [0, 0, 9, 0, 0, 0], [(.48, .53, .04, .04, [900., 860., 780.])], boxes, [],
                ([.5, .5, .02], [.5, .4, 1.], 72))


TEST["nook"] = nook


def weighted(tally, spp):
    """Variance-weighted problem, the size of a one-sigma residual in units of s, and the noise floor."""
    p = problem(tally, spp)
    t = tally.astype(np.float64)
    f, f2 = t[..., :3]/spp, t[..., 3]/spp
    vp = box((f2-(f*f).sum(-1)).clip(0)/(spp-1)/3, 2)
    eps = FLOOR*vp.mean()
    scale = 1/(1/(vp+eps)).mean()                                 # data.problem divides by this mean
    return p, float(np.sqrt(3*scale)), dict(scale=scale, eps=eps)


def fixed(tally, spp):
    """The published weighting, alpha = 0.2. Its unit is the image mean, as weights carry no noise scale."""
    p = problem(tally, spp, weighting="fixed")
    return p, float(np.sqrt((p["P"].astype(np.float64)**2).sum(-1)).mean())


# ---- synthetic --------------------------------------------------------------

def picture(n):
    """Lighting with a ramp, a step, soft shading and one-pixel bright lines."""
    y, x = np.mgrid[:n, :n]/n
    v = .4+.5*x+.25*np.sin(5*y)*np.cos(4*x)
    v = np.where((x > .55) & (y > .3), .45*v, v)
    lines = np.zeros((n, n), bool)
    lines[n//5, n//8:7*n//8] = lines[n//8:7*n//8, n//4] = True
    d = np.arange(n//2)
    lines[n//3+d, n//3+d] = True                                  # a diagonal stresses the grid coarsening
    v = v+1.5*lines
    return v[..., None]*np.array([1., .9, .75])


def synthetic(kind, n=192, spp=4, seed=0):
    """Per-sample tallies with the renderer's layout. All noise has zero mean, so L2 is unbiased.

    clean      Gaussian noise only
    outliers   0.1% of difference samples get a large error of random sign
    fireflies  0.2% of base samples carry a large positive spike; the rest are darkened to keep the mean
    """
    r, true = np.random.default_rng(seed), picture(n)
    t = np.zeros((n, n, native.TALLY))
    steps = ((0, 1), (0, -1), (1, 0), (-1, 0))
    for _ in range(spp):
        f = true+.35*true*r.standard_normal((n, n, 1))+.05*r.standard_normal((n, n, 3))
        if kind == "fireflies":
            q = .002
            f = f+true*((r.random((n, n, 1)) < q)-q)*150
        t[..., :3] += f
        t[..., 3] += (f*f).sum(-1)
        for j, (dy, dx) in enumerate(steps):
            y, x = np.mgrid[:n, :n]
            ok = (0 <= y+dy) & (y+dy < n) & (0 <= x+dx) & (x+dx < n)
            d = true[(y+dy).clip(0, n-1), (x+dx).clip(0, n-1)]-true
            d = d+(.02+.1*np.abs(d))*r.standard_normal((n, n, 3))
            if kind == "outliers":
                d = d+(r.random((n, n, 1)) < .001)*r.choice((-1, 1), (n, n, 1))*6*true
            d = d*ok[..., None]
            t[..., 4+3*j:7+3*j] += d
            t[..., 16+j] += (d*d).sum(-1)
    flat = dict(albedo=np.ones((n, n, 3)), emit=np.zeros((n, n, 3)))
    return t.astype(np.float32), true, flat


# ---- rendered ---------------------------------------------------------------

def reference(name, w, h, spp):
    """GPU reference in two independent halves, cached in the ignored work folder."""
    path = native.WORK/f"l1ref_{name}_{w}x{h}_{spp}.npz"
    if not path.exists():
        import torch
        import gpu
        s = parent_scene(name)
        k, st = gpu.Kernels(names=["k_sample"]), gpu.scene_tensor(s)
        p, n = (torch.from_numpy(v).cuda() for v in native.gbuffer(s, w, h)[:2])
        half = [gpu.sample(k, st, p, n, spp//2, seed, False)[..., :3].cpu().numpy()/(spp//2) for seed in (901, 902)]
        np.savez(path, a=half[0], b=half[1])
    d = np.load(path)
    return (d["a"]+d["b"])/2, d["a"], d["b"]


def rendered(name, w, h, spp, seed):
    s = parent_scene(name)
    pos, nrm, alb, emit = native.gbuffer(s, w, h)
    return native.sample(s, pos, nrm, spp, seed, True), dict(pos=pos, nrm=nrm, albedo=alb, emit=emit)


def add_history(name, w, h, prob, info, look, seed, old_spp=32, camera=.03, lamp=.08, cap=None):
    """Adds a reprojected previous frame. Camera and lamp both move, so some history is missing or stale.

    Geometry tests catch pixels that were hidden. Nothing here detects changed light: that is what the
    robust loss has to reject. It can only do so if history does not outweigh the new samples by much,
    so `cap` limits the history weight to a multiple of the new weight.
    The returned mask marks missing history and is used for scoring only.
    """
    s = parent_scene(name)
    s.eye[0] += camera
    s.lamp[0].x = min(max(s.lamp[0].x+lamp, .01), .99-s.lamp[0].sx)
    pos, nrm, _, _ = native.gbuffer(s, w, h)
    t = native.sample(s, pos, nrm, old_spp, seed+5000, False).astype(np.float64)
    mean = t[..., :3]/old_spp
    var = box((t[..., 3]/old_spp-(mean**2).sum(-1)).clip(0)/(old_spp-1)/3, 2)
    get = lambda v: np.array([v[i] for i in range(3)])
    v = look["pos"].astype(np.float64)-get(s.eye)
    r, u, z = get(s.right), get(s.up), (v@get(s.fwd)).clip(1e-6)
    x = ((v@r)/(r@r)/z*h+w)/2-.5                                  # inverse of trace.h `primary`
    y = (h-(v@u)/(u@u)/z*h)/2-.5
    xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    xi, yi = xi.clip(0, w-1), yi.clip(0, h-1)
    ok &= np.linalg.norm(pos[yi, xi]-look["pos"], axis=-1) < 4*z/h
    ok &= (nrm[yi, xi]*look["nrm"]).sum(-1) > .9
    b = info["scale"]/(var[yi, xi]+info["eps"])*ok
    if cap:
        b = np.minimum(b, cap*prob["a"])
    H = np.where(ok[..., None], mean[yi, xi], prob["P"])
    return dict(prob, **robust.pack(H=H, b=b)), ~ok


def merge(p):
    """History as plain weighted L2: both data terms become one."""
    return robust.reweight(p, p["P"], None)


# ---- scoring (the only place that sees a reference) --------------------------

def tophat(v, r=1):
    """Bright detail narrower than 2r+1 pixels."""
    def run(m, f):
        for ax in (0, 1):
            q = np.pad(m, [(r, r) if k == ax else (0, 0) for k in (0, 1)], mode="edge")
            m = f(np.lib.stride_tricks.sliding_window_view(q, 2*r+1, ax), -1)
        return m
    return v-run(run(v, np.min), np.max)


def score(x, ref, look, stale=None):
    """All values in percent, on the shaded image, lamps excluded."""
    a = look["albedo"]
    e, base = ((x-ref)*a).astype(np.float64), (ref*a).astype(np.float64)
    level = np.sqrt((base**2).sum(-1).mean())
    size = np.sqrt((e*e).sum(-1))
    lum, rl = (x*a).mean(-1), base.mean(-1)
    thin = tophat(rl)
    mask = thin > .15*rl.mean()
    out = dict(error=100*np.sqrt((size**2).mean())/level,
               brightness=100*(lum.mean()/rl.mean()-1),           # negative means light was lost
               p999=100*np.quantile(size, .999)/level,            # leftover spikes
               thin_pixels=int(mask.sum()))
    if mask.any():
        out["thin_error"] = 100*np.sqrt((size[mask]**2).mean())/level
        out["thin_contrast"] = 100*tophat(lum)[mask].sum()/thin[mask].sum()
    if stale is not None and stale.any():
        out["missing_history_error"] = 100*np.sqrt((size[stale]**2).mean())/level
    return {k: v if isinstance(v, int) else float(v) for k, v in out.items()}

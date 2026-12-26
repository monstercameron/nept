"""Score circuit mixers on held-out blackout, dimming and moved-blocker states.

Squared errors use two independently seeded references a and b. The product
(p-a)*(p-b) is an unbiased estimate of the squared error of p, because the
reference noise is independent and drops out of the expectation. The noise of
the candidate itself stays in.
"""
import json
from pathlib import Path
import sys
import numpy as np
from transfer_fit import features, mapping, design

ROOT = Path(__file__).resolve().parents[2] / ".research/range-quality"
LUMA = np.array([.2126, .7152, .0722], dtype="f")


def rgb9e5(x):
    """Shared-exponent packing for a nonnegative field. Four bytes per vertex."""
    x = np.clip(x, 0, 65408).astype(float)
    top = x.max(axis=1)
    e = np.maximum(-16, np.floor(np.log2(np.maximum(top, 1e-30)))) + 16
    scale = 2. ** (e - 24)
    e = np.where(np.floor(top / scale + .5) == 512, e + 1, e)
    scale = 2. ** (e - 24)
    m = np.minimum(511, np.floor(x / scale[:, None] + .5)).astype(np.uint32)
    word = m[:, 0] | m[:, 1] << 9 | m[:, 2] << 18 | e.astype(np.uint32) << 27
    return word, (m * scale[:, None]).astype("f")


def progression(order):
    masks = [0]
    for i in order:
        masks.append(masks[-1] | 1 << i)
    return masks


class Study:
    def __init__(self, tag):
        self.root = ROOT / tag
        self.meta = {k: json.loads((self.root / f"{k}.json").read_text()) for k in ("fit", "refa", "refb", "live")}
        for key in ("vertices", "meshHash", "poseHash", "shader", "orders"):
            if len({json.dumps(m[key]) for m in self.meta.values()}) != 1:
                raise ValueError("Mismatched captures: " + key)
        m = self.meta["fit"]
        self.n = m["vertices"]
        if set(m["fitMasks"]) & set(m["heldOut"]):
            raise ValueError("Test leakage")
        ids = np.fromfile(self.root / "groups.u32", "<u4")
        area = np.fromfile(self.root / "areas.f32", "<f4").astype(float)
        p = np.fromfile(self.root / "points.f32", "<f4").reshape(-1, 3)
        self.area = np.where((ids > 0) & (ids < m["groups"]), area, 0)
        crate = m["blocker"]["id"]
        self.static = self.area * (ids != crate)
        old = p[ids == crate].mean(axis=0)
        new = old + np.array(m["blocker"]["shift"])
        d_old, d_new = (np.linalg.norm(p - c, axis=1) for c in (old, new))
        self.regions = dict(
            world=self.area, shell=self.area * (ids == 1), props=self.area * (ids > 1),
            static=self.static,
            old_spot=self.static * ((d_old < 1.) & (d_old <= d_new)),
            new_spot=self.static * ((d_new < 1.) & (d_new < d_old)),
            far=self.static * ((d_old > 3) & (d_new > 3)),
            crate=self.area * (ids == crate))
        # One-metre cells for the worst local patch. Skip slivers.
        used = self.area > 0
        if not np.isfinite(p[used]).all():
            raise ValueError("Active vertex without a position")
        # Unused padding vertices have no position. They carry no area.
        cell = np.floor(p[used] - p[used].min(axis=0)).astype(int)
        self.cell = np.zeros(self.n, int)
        self.cell[used] = np.unique(cell, axis=0, return_inverse=True)[1].ravel()
        self.cache = {}

    def field(self, folder, name):
        key = (folder, str(name))
        if key not in self.cache:
            x = np.fromfile(self.root / folder / f"{name}.f32", "<f4").reshape(self.n, 4)[:, :3]
            if not np.isfinite(x).all() or x.min() < 0:
                raise ValueError(f"Invalid field {key}")
            self.cache[key] = x.copy()
        return self.cache[key]

    def refs(self, pose, name):
        return self.field("refa-" + pose, name), self.field("refb-" + pose, name)

    def score(self, p, refs, names):
        a, b = refs
        square = np.sum((p - a).astype(float) * (p - b), axis=1)
        power = np.sum(a.astype(float) * b, axis=1)
        out = {}
        for k in names:
            w = self.regions[k]
            out[k] = 100 * float(np.sqrt(max(0, w @ square) / (w @ power)))
        w = self.regions["static"]
        mass = np.bincount(self.cell, w)
        local = np.bincount(self.cell, w * square) / np.maximum(mass, 1e-9)
        out["worst_cell"] = 100 * float(np.sqrt(max(0, local[mass > .25].max()) / (w @ power / w.sum())))
        return out


def main(tag):
    s = Study(tag)
    meta = s.meta["fit"]
    fit = meta["fitMasks"]
    n = s.n
    y = np.stack([s.field("fit-rest", m) for m in fit]).reshape(len(fit), -1)
    lamps, full = (s.field("fit-rest", m) for m in (4095, 0))
    alone = np.stack([s.field("fit-rest", 4095 ^ 1 << i) - lamps for i in range(12)])
    loss = np.stack([full - s.field("fit-rest", 1 << i) for i in range(12)])
    coeff = (mapping(fit, False).astype("f") @ y).reshape(13, n, 3).astype("<f2").astype("f")
    del y

    def power(mask, dim=None):
        x = features([mask], False)[0].astype("f")
        if dim:
            x[dim[0]] = dim[1]
        return x

    def add(x):
        return np.maximum(0, lamps + np.tensordot(x, alone, 1))

    def subtract(x):
        return np.maximum(0, full - np.tensordot(1 - x, loss, 1))

    def affine(x):
        return np.maximum(0, coeff[0] + np.tensordot(x, coeff[1:], 1))

    snap = lambda pose, mask: rgb9e5(s.field("fit-" + pose, mask))[1]
    orders = {k: progression(v) for k, v in meta["orders"].items()}
    base = ("world", "shell", "props")
    result = dict(captures={k: {q: v for q, v in m.items() if q not in ("heldOut", "fitMasks")} for k, m in s.meta.items()},
                  fit_states=len(fit), held_out=meta["heldOut"],
                  areas={k: float(w.sum()) for k, w in s.regions.items()})

    # 1. One circuit fails per event. Score states with 2 to 10 failures.
    rows = []
    for name, masks in orders.items():
        for k in range(2, 11):
            m = masks[k]
            refs = s.refs("rest", m)
            before = s.refs("rest", masks[k - 1])
            step = [r - q for r, q in zip(refs, before)]
            guesses = {f.__name__: (f(power(m)), f(power(masks[k - 1]))) for f in (add, subtract, affine)}
            guesses["snapshot"] = snap("rest", m), snap("rest", masks[k - 1])
            if name == "scatter":
                for age in (1, 4, 24, 48):
                    guesses[f"live_{age}"] = s.field("live-rest", f"{k}-{age}"), s.field("live-rest", f"{k-1}-48")
                # The live field one frame before the failure plus a stored step.
                old = s.field("live-rest", f"{k-1}-48")
                guesses["live_plus_step"] = np.maximum(0, old + snap("rest", m) - snap("rest", masks[k - 1])), old
            for g, (p, q) in guesses.items():
                row = dict(order=name, event=k, method=g, **s.score(p, refs, base))
                row["step"] = s.score(p - q, step, ("world",))["world"]
                rows.append(row)
    result["blackout"] = rows

    # 2. Dim the next circuit at a power the table never saw.
    rows = []
    for d in meta["dims"]:
        m, c, level = d["mask"], d["circuit"], d["level"]
        refs = s.refs("rest", f"{m}-{c}-{level*100:g}")
        x = power(m, (c, level))
        blend = level * snap("rest", m) + (1 - level) * snap("rest", m | 1 << c)
        for g, p in dict(add=add(x), subtract=subtract(x), affine=affine(x), snapshot=blend).items():
            rows.append(dict(mask=m, circuit=c, level=level, method=g, **s.score(p, refs, base)))
    result["dimming"] = rows

    # 3. The blocker moves or disappears. The tables know only the rest pose.
    rows, stale = [], []
    near = ("static", "old_spot", "new_spot", "far")
    masks = orders["scatter"]
    for pose in ("moved", "gone"):
        names = near + (("crate",) if pose == "moved" else ())
        for k in range(1, 12):
            m, q = masks[k], masks[k - 1]
            refs = s.refs(pose, m)
            guesses = dict(
                stale_affine=affine(power(m)), stale_snapshot=snap("rest", m),
                # Start from the solved field for the current room and subtract
                # the rest-pose contribution of the circuit that just failed.
                anchored=np.maximum(0, s.field("fit-" + pose, q) + snap("rest", m) - snap("rest", q)),
                rebuilt=snap(pose, m))
            if pose == "moved" and 4 <= k < 8 or pose == "gone" and k >= 8:
                for age in (1, 24, 48):
                    guesses[f"live_{age}"] = s.field("live-moving", f"{k}-{age}")
                guesses["live_plus_step"] = np.maximum(0, s.field("live-moving", f"{k-1}-48") + snap("rest", m) - snap("rest", q))
            rows += [dict(pose=pose, event=k, method=g, **s.score(p, refs, names)) for g, p in guesses.items()]
            # Area whose bounce is visibly wrong and exceeds reference noise.
            mean = .5 * (refs[0] + refs[1]) @ LUMA
            noise = abs(refs[0] - refs[1]) @ LUMA
            for g in guesses:
                error = (guesses[g] @ LUMA) - mean
                bad = (abs(error) > .1 * mean + .002) & (abs(error) > 2 * noise)
                stale.append(dict(pose=pose, event=k, method=g,
                                  **{r: float(s.regions[r] @ bad) for r in near},
                                  too_bright=float(s.static @ (bad & (error > 0)))))
    result["blocker"], result["stale_area_m2"] = rows, stale

    # 4. Endpoints. No ceiling bounce may survive a full blackout.
    result["endpoints"] = dict(
        blackout_ceiling_residual={f.__name__: float(abs(f(power(4095)) - affine(power(4095)) if f is affine else f(power(4095)) - lamps).max()) for f in (add, affine)},
        reset_affine=s.score(affine(power(0)), s.refs("rest", 0), base),
        reset_add=s.score(add(power(0)), s.refs("rest", 0), base),
        blackout_affine=s.score(affine(power(4095)), s.refs("rest", 4095), base))
    reference = []
    for m in meta["heldOut"]:
        a, b = s.refs("rest", m)
        w = s.regions["world"]
        reference.append(100 * float(np.sqrt(w @ np.sum((a - b).astype(float) ** 2, axis=1) / (w @ np.sum(a.astype(float) * b, axis=1)))))
    result["reference_seed_difference"] = float(np.mean(reference))
    result["bytes"] = dict(affine_half_rgba=n * 13 * 8, affine_half_rgb=n * 13 * 6, round_rgb9e5=n * 13 * 4, two_state_rgb9e5=n * 8)

    # Tables for the GPU pass benchmark.
    packed = np.zeros((n, 13, 4), "<f2")
    packed[..., :3] = coeff.transpose(1, 0, 2)
    packed.tofile(s.root / "affine.bin")
    np.stack([rgb9e5(s.field("fit-rest", m))[0] for m in masks]).astype("<u4").tofile(s.root / "round.bin")

    def table(rows, columns, keep=lambda r: True):
        methods = list(dict.fromkeys(r["method"] for r in rows if keep(r)))
        summary = {}
        for g in methods:
            pick = [r for r in rows if r["method"] == g and keep(r)]
            summary[g] = {c: dict(mean=round(float(np.mean([r[c] for r in pick])), 3), worst=round(max(r[c] for r in pick), 3)) for c in columns if c in pick[0]}
            print(f"{g:15}", "  ".join(f"{c} {v['mean']:.2f}/{v['worst']:.2f}" for c, v in summary[g].items()))
        return summary

    summary = {}
    for o in orders:
        print("\nblackout", o, "mean/worst %")
        summary["blackout_" + o] = table(rows=result["blackout"], columns=base + ("worst_cell", "step"), keep=lambda r: r["order"] == o)
    print("\ndimming")
    summary["dimming"] = table(result["dimming"], base + ("worst_cell",))
    for pose, window in (("moved", range(4, 8)), ("gone", range(8, 12))):
        print("\nblocker", pose, "events", *window)
        inside = lambda r: r["pose"] == pose and r["event"] in window
        summary[pose] = table(result["blocker"], near + ("crate", "worst_cell"), inside)
        print("wrong area m2")
        summary[pose + "_area_m2"] = table(result["stale_area_m2"], near + ("too_bright",), inside)
    result["summary"] = summary
    print("\nblocker by event: old spot / new spot %")
    for pose, window in (("moved", range(4, 8)), ("gone", range(8, 12))):
        for g in ("stale_snapshot", "anchored", "live_plus_step", "live_1", "live_48", "rebuilt"):
            print(pose, f"{g:15}", *(f"{r['old_spot']:.0f}/{r['new_spot']:.0f}" for r in rows if r["pose"] == pose and r["method"] == g and r["event"] in window))
    print("areas", result["areas"])
    print("\n", result["endpoints"], result["reference_seed_difference"], result["bytes"])
    (s.root / "score.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])

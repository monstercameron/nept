"""Tuning, gate, drift and confirmation. Usage: experiment.py STAGE [ARGS]; slot.py lists the stages."""
import json
import sys

import numpy as np

from common import CONFIRM, GATE, OUT, P, TUNE, Folds, Sequence, config, errors, make_scene, reference, temporal

FRAMES, FIRST = 10, 2  # frames per sequence, first scored frame
# budget in ms, factor on the trace time. Factors other than 1 are a cost model, not a measurement.
SETTINGS = {"4ms": (4., 1.), "16ms": (16., 1.), "model_16ms_trace10": (16., 10.)}
MEASURED = [s for s, (_, f) in SETTINGS.items() if f == 1]

KERNEL = dict(scale=(.4, .6, .8, 1., 1.4, 2.), px=(1., 1.5, 2.5))
STEP = dict(iters=(1, 2, 4, 8, 16, 32), alpha=(.25, .5, 1., 2.), neighbours=(6, 12), rebuild=(1, 2, 4))
COMMON = dict(emission=(0, 1), ema=(1., .7, .4))
PCA, CAP = dict(guard_hi=(.12, .16, .2, .25)), dict(cap=(.25, .5, 1., 2., 4.))
WARM = dict(iters=(1, 2), keep=(.5, .8, .95, 1.), alpha=STEP["alpha"], neighbours=(6, 12))
WARM_ONLY = dict(COMMON, emission=(0,))  # carried displacements need the same photons every frame
ARMS = {  # start values, then the values searched one parameter at a time
    "fixed": (dict(splat=0, px=2.), dict(px=(1., 1.5, 2., 2.5, 3., 4., 6., 8.)) | COMMON),
    "knn": (dict(splat=1), KERNEL | COMMON),
    "diff": (dict(splat=2), KERNEL | COMMON),
    "relax_free": (dict(splat=1, iters=4), STEP | KERNEL | COMMON),
    "relax_pca": (dict(splat=1, iters=4, guard=1), STEP | PCA | KERNEL | COMMON),
    "relax_cap": (dict(splat=2, iters=4, guard=2), STEP | CAP | KERNEL | dict(splat=(1, 2)) | COMMON),
    "warm_pca": (dict(splat=1, iters=1, guard=1, keep=.8), WARM | PCA | KERNEL | WARM_ONLY),
    "warm_cap": (dict(splat=2, iters=1, guard=2, keep=.8), WARM | CAP | KERNEL | dict(splat=(1, 2)) | WARM_ONLY),
}
for a in ("relax_free", "relax_pca", "relax_cap"):  # charged for one iteration only: a free, perfect one-step network
    # One neighbour search per iteration, so the charge always covers a full search and step.
    ARMS["ideal_" + a[6:]] = (ARMS[a][0], {k: v for k, v in ARMS[a][1].items() if k != "rebuild"})
STILL = ("fixed", "knn", "diff")
MOVING = ("relax_free", "relax_pca", "relax_cap", "warm_pca", "warm_cap")
IDEAL = ("ideal_free", "ideal_pca", "ideal_cap")
KEYS = ("smape", "nrmse", "flux", "total", "sharpness", "peak_abs", "peak_signed", "temporal")


def charge(arm, st, c, factor):
    """Milliseconds billed for one frame."""
    share = 1 / max(1, c.iters) if arm.startswith("ideal") else 1
    return 1e3 * (factor * st.trace + share * st.relax + st.splat)


def fit(arm, kw, scene, setting):
    """Photon count that fills the budget. Uses time only, never image error."""
    budget, factor = SETTINGS[setting]
    n = 8000
    for _ in range(3):
        c = config(**kw, n=n)
        q = Sequence(scene, c)
        t = np.median([charge(arm, q.step()[1], c, factor) for _ in range(4)][1:])
        n = int(np.clip(n * budget / t, 300, 1_500_000))
    return n


def refs(kind, seed, frames=FRAMES):
    """Cached reference images, one per frame."""
    f = OUT / "refs" / f"{kind}_{seed}_{frames}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        s = make_scene(kind, seed)
        np.save(f, np.stack([reference(s, t) for t in range(frames)]))
    return np.load(f)


def save(name, data):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(data, indent=1))


def load(name):
    return json.loads((OUT / name).read_text())


def objective(arm, kw, setting):
    """Geometric mean of both image errors on the tuning scenes."""
    total = []
    for kind, seed in TUNE:
        s, R = make_scene(kind, seed), refs(kind, seed)
        q = Sequence(s, config(**kw, n=fit(arm, kw, s, setting)))
        for t in range(6):
            img, _ = q.step()
            if t >= FIRST:
                e = errors(img, R[t])
                total.append(.5 * np.log(e["smape"] * e["nrmse"]))
    return float(np.exp(np.mean(total)))


def tune(arm, setting):
    start, space = ARMS[arm]
    best, seen = dict(start), {}

    def score(kw):
        key = json.dumps(kw, sort_keys=True)
        if key not in seen:
            seen[key] = objective(arm, kw, setting)
        return seen[key]

    for _ in range(2):  # two passes of coordinate search
        before = dict(best)
        for name, values in space.items():
            best = min([best] + [best | {name: v} for v in values], key=score)
        if best == before:
            break
    at_edge = [k for k, v in space.items() if len(v) > 2 and k in best and best[k] in (v[0], v[-1])]
    save(f"tune_{arm}_{setting}.json", dict(arm=arm, setting=setting, config=best, score=score(best), tried=len(seen), at_edge=at_edge))
    print(arm, setting, best, f"{score(best):.4f}", "at the end of its range:", at_edge)


def tuned(setting):
    return {a: load(f"tune_{a}_{setting}.json") for a in ARMS}


def sequence(arm, kw, kind, seed, setting):
    """Scores one arm on one sequence. Returns the mean over frames and the per-frame values."""
    s, R = make_scene(kind, seed), refs(kind, seed)
    c = config(**kw, n=fit(arm, kw, s, setting))
    q, before, rows = Sequence(s, c), None, []
    for t in range(FRAMES):
        img, st = q.step()
        if t >= FIRST:
            f = folds(kind, seed, t, R[t])
            rows.append(errors(img, R[t]) | f.measure(img) | dict(temporal=temporal(img, before, R[t], R[t - 1]),
                        ms=charge(arm, st, c, SETTINGS[setting][1]), outside=st.outside, moved=st.moved))
        before = img
    out = {k: float(np.nanmean([r[k] for r in rows])) if np.isfinite([r[k] for r in rows]).any() else None for k in KEYS}
    out |= dict(arm=arm, kind=kind, seed=seed, n=c.n, ms=float(np.median([r["ms"] for r in rows])),
                moved=float(np.mean([r["moved"] for r in rows])), outside=float(np.sum([r["outside"] for r in rows])),
                signed_by_frame=[r["peak_signed"] for r in rows])
    return out


_folds = {}


def folds(kind, seed, t, ref):
    if (kind, seed, t) not in _folds:
        _folds[kind, seed, t] = Folds(ref, P // 2 if kind == "step" else None)
    return _folds[kind, seed, t]


def evaluate(split, setting, kind):
    """One scene kind of the gate or confirmation set. Arms are interleaved on every sequence."""
    arms = STILL + MOVING + (IDEAL if split == "gate" else ())
    best, rows = tuned(setting), []
    for k, seed in {"gate": GATE, "confirm": CONFIRM}[split]:
        if k == kind:
            for i in np.random.default_rng(seed).permutation(len(arms)):
                rows.append(sequence(arms[i], best[arms[i]]["config"], k, seed, setting))
    save(f"{split}_{setting}_{kind}.json", rows)


def drift(setting):
    """60 frames on one gate scene: does carrying displacements push folds away from the truth?"""
    s, best, out = make_scene(*GATE[0]), tuned(setting), {}
    marks = list(range(9, 60, 10))
    F = [Folds(reference(s, t)) for t in marks]
    for arm in STILL + MOVING:
        kw = best[arm]["config"]
        q, rows = Sequence(s, config(**kw, n=fit(arm, kw, s, setting))), []
        for t in range(60):
            img, st = q.step()
            if t in marks:
                rows.append(F[marks.index(t)].measure(img) | dict(frame=t, moved=st.moved))
        out[arm] = rows
    save(f"drift_{setting}.json", out)


def precision():
    """Disagreement between two reference grids, for scale."""
    out = {}
    for kind in dict(GATE):
        s = make_scene(kind, 0)
        a, b = reference(s, 0), reference(s, 0, shift=.13)
        out[kind] = errors(a, b) | Folds(b, P // 2 if kind == "step" else None).measure(a)
    save("reference.json", out)
    print(json.dumps(out, indent=1))


def interval(x, kinds, rng):
    """Mean and 95% bootstrap interval. Resamples sequences within each scene kind."""
    x, kinds = np.asarray(x, float), np.asarray(kinds)
    groups = [np.flatnonzero(kinds == k) for k in np.unique(kinds)]
    draws = [x[np.concatenate([rng.choice(g, len(g)) for g in groups])].mean() for _ in range(4000)]
    return [float(x.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))]


def compare(rows, arm, control):
    """Rules 3 and 4 of the README. Ratios are arm / control - 1, so negative is better."""
    a, b = ({(r["kind"], r["seed"]): r for r in rows if r["arm"] == x} for x in (arm, control))
    keys, rng = sorted(a), np.random.default_rng(0)
    lined = [k for k in keys if a[k]["peak_abs"] is not None and b[k]["peak_abs"] is not None]  # sequences with folds
    ratio = lambda m: interval([np.log(a[k][m] / b[k][m]) for k in keys], [k[0] for k in keys], rng)
    diff = lambda f: interval([f(a[k]) - f(b[k]) for k in lined], [k[0] for k in lined], rng)
    creep = lambda r: abs(np.nanmean(r["signed_by_frame"][-4:]) - np.nanmean(r["signed_by_frame"][:4]))
    out = {m: [float(np.expm1(v)) for v in ratio(m)] for m in ("smape", "nrmse", "flux", "temporal", "ms")}
    out |= dict(peak_abs=diff(lambda r: r["peak_abs"]), sharpness=diff(lambda r: r["sharpness"]),
                signed=diff(lambda r: abs(r["peak_signed"])),
                creep=diff(creep))
    better = all(out[m][0] <= -.05 and out[m][2] < 0 for m in ("smape", "nrmse"))
    checks = dict(flux=out["flux"][2] <= .05, peak_abs=out["peak_abs"][2] <= .1, sharpness=out["sharpness"][1] >= -.05,
                  temporal=out["temporal"][2] <= .02, signed=out["signed"][2] <= .05, creep=out["creep"][2] <= .05,
                  time=out["ms"][0] <= .05, surfaces=all(a[k]["outside"] == 0 for k in keys))
    return out | dict(sequences=len(keys), with_folds=len(lined), better=better, checks=checks, passed=better and all(checks.values()))


def gate(result):
    """Only settings with measured time can open the gate. The trace cost model is reported on its own."""
    is_open = any(result[s]["ideal_step"]["passed"] for s in MEASURED)
    model = any(result[s]["ideal_step"]["passed"] for s in SETTINGS if s not in MEASURED)
    return dict(gate_open=is_open, passes_only_in_cost_model=model and not is_open)


def report(split):
    result = {}
    for setting in SETTINGS:
        rows = [r for k in dict({"gate": GATE, "confirm": CONFIRM}[split]) for r in load(f"{split}_{setting}_{k}.json")]
        best = tuned(setting)
        pick = lambda names: min(names, key=lambda n: best[n]["score"])  # chosen on the tuning scenes only
        control, moving = pick(STILL), pick(MOVING)
        r = dict(control=control, moving=moving, relaxation=compare(rows, moving, control),
                 means={a: {m: float(np.mean([x[m] for x in rows if x["arm"] == a and x[m] is not None])) for m in KEYS + ("ms", "n")}
                        for a in {x["arm"] for x in rows}})
        if split == "gate":
            r["ideal"] = pick(IDEAL)
            r["ideal_step"] = compare(rows, r["ideal"], control)
        result[setting] = r
    if split == "gate":
        result |= gate(result)
    save(f"{split}_report.json", result)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    {"tune": tune, "evaluate": evaluate, "drift": drift, "precision": precision, "report": report,
     "refs": lambda kind, seed: refs(kind, int(seed))}[sys.argv[1]](*sys.argv[2:])

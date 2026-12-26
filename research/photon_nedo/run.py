"""Frozen cloth network on photon relaxation. Usage: run.py MINUTES [--all]

Stops after the energy stage if the network loses there. --all continues for information and cannot change the verdict.
"""
import os

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"

import json
import sys
import time

import numpy as np

import photons as ph
from nedo import Nedo
from photons import FLOOR, Classic, Learned, base, known, mass_errors, solve, water

TUNE = base.TUNE  # settings are chosen here
FRESH = [(k, s) for k in ("waves", "cross") for s in (1000, 1001)]  # the baseline's training seeds; not its gate or confirmation
MARKS = (1, 4, 10, 30)
RHO = (.003, .006, .0125, .025, .05, .1)
NETS = ("nedo", "scrambled", "step_only")
OPTIONS = {"classic": [(a, b) for a in (.25, .5, 1.) for b in (0., .6)], **{a: [(r,) for r in RHO] for a in NETS}}
KERNELS = [dict(splat=0, px=x) for x in (2., 3., 4.)] + [dict(splat=s, scale=x) for s in (1, 2) for x in (.6, 1., 1.4)]
MARGIN = -np.log(.95)  # 5% lower
LIMITS = dict(flux=.05, peak_abs=.1, signed=.05, sharpness=.05, drift=.005)
TURN = np.sqrt(.5) * np.array([[1., -1.], [1., 1.]])
BASES = {"quarter_turn": FLOOR @ np.array([[0., -1.], [1., 0.]]), "eighth_turn": FLOOR @ TURN,
         "wall": np.array([[1., 0.], [0., 1.], [0., 0.]]),
         "tilted": np.linalg.qr(np.array([[1., .3], [.5, -1.], [-.4, .8]]))[0]}
_nets = {}


def step(arm, option, **kw):
    if arm == "classic":
        return Classic(*option)
    seed = 0 if arm == "scrambled" else None
    if seed not in _nets:
        _nets[seed] = Nedo(seed)
    if arm == "raw":
        kw |= dict(odd=False, descent=False)
    return Learned(_nets[seed], *option, direction=arm != "step_only", graph=arm != "no_graph", **kw)


def wins(a, b):
    """At least 5% lower on average and lower in every scene. Inputs are logarithms per scene."""
    a, b = np.asarray(a), np.asarray(b)
    return bool((b - a).mean() >= MARGIN and (a < b).all())


def energy_rules(e, t):
    """e[arm][mark]: log of the remaining energy per scene. Classic at 30 costs far less than one network pass."""
    same = all(wins(e["nedo"][t], e[a][t]) for a in ("classic", "scrambled", "step_only"))
    return dict(iteration=t, equal_steps=same, useful=same and all(wins(e["nedo"][t], e["classic"][m]) for m in MARKS))


def image_rules(rows):
    """rows[arm]: one dict of measures per scene. Every arm uses its own best iteration count and kernel."""
    log = lambda a: [.5 * np.log(r["smape"] * r["nrmse"]) for r in rows[a]]
    mean = lambda a, f: float(np.mean([f(r) for r in rows[a]]))
    ratio = mean("nedo", lambda r: r["flux"]) / mean("still", lambda r: r["flux"]) - 1
    rise = lambda f: mean("nedo", f) - mean("still", f)
    out = {f"beats_{a}": wins(log("nedo"), log(a)) for a in rows if a not in ("nedo", "raw", "no_graph")}
    return out | dict(flux=ratio <= LIMITS["flux"], peak_abs=rise(lambda r: r["peak_abs"]) <= LIMITS["peak_abs"],
                      signed=rise(lambda r: abs(r["peak_signed"])) <= LIMITS["signed"],
                      sharpness=rise(lambda r: r["sharpness"]) >= -LIMITS["sharpness"])


def known_rules(rows):
    """The guarded network must neither move mass across the cuts nor make the distribution worse than leaving it alone."""
    mine = [r for r in rows if r["arm"] == "nedo" and r["cap"]]
    return bool(mine) and all(max(map(abs, r["drift"].values())) <= LIMITS["drift"] and r["leaked"] <= LIMITS["drift"]
                              and r["bins"] <= r["bins_still"] for r in mine)


def score(problem, ref, folds, shift, kernel):
    img = ph.image(problem, shift, kernel)
    return base.errors(img, ref) | folds.measure(img)


def main(minutes, everything):
    t0, result = time.time(), {}

    def stage(name, data):
        result[name] = data
        out = ph.HERE / "results"
        out.mkdir(exist_ok=True)
        (out / "first.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
        print(f"{name}, {time.time() - t0:.0f}s: {json.dumps(data)[:1500]}", flush=True)

    def run(*args, **kw):
        if time.time() - t0 > 60 * minutes:
            raise SystemExit("DEADLINE: incomplete, no verdict")
        return solve(*args, **kw)

    # 1. Energy on the tuning scenes. Each arm picks its best setting for each iteration count.
    tune = [water(*s) for s in TUNE]
    paths = {a: [[run(p, step(a, o), MARKS) for p in tune] for o in options] for a, options in OPTIONS.items()}
    logs = {a: {t: [[float(np.log(r[t][1] + 1e-12)) for r in scenes] for scenes in all_] for t in MARKS} for a, all_ in paths.items()}
    pick = {a: {t: int(np.argmin(np.mean(logs[a][t], 1))) for t in MARKS} for a in OPTIONS}
    best = {a: {t: logs[a][t][pick[a][t]] for t in MARKS} for a in OPTIONS}
    rules = [energy_rules(best, t) for t in MARKS]
    chosen = max(rules, key=lambda r: (r["useful"], r["equal_steps"],
                                       np.mean(best["classic"][r["iteration"]]) - np.mean(best["nedo"][r["iteration"]])))
    T = chosen["iteration"]
    rho = OPTIONS["nedo"][pick["nedo"][T]]
    stage("tuning_energy", dict(remaining={a: {t: [float(np.exp(np.mean(x))) for x in logs[a][t]] for t in MARKS} for a in OPTIONS},
                                options=OPTIONS, rules=rules, iteration=T, rho=rho[0], rho_at_edge=rho[0] in (RHO[0], RHO[-1]),
                                photons=[len(p.home) for p in tune], macs_per_photon_and_pass=step("nedo", rho).net.macs))

    # 2. Known answers, at the setting chosen above, with and without the displacement limit.
    rows = []
    for name in ("uniform", "square", "fold"):
        for random in (False, True):
            p = known(name, random)
            for arm in ("classic", "nedo", "raw"):
                option = OPTIONS[arm][pick[arm][T]] if arm in OPTIONS else rho
                for cap in (1., None):
                    s = step(arm, option)
                    shift = run(p, s, (T,), cap=cap)[T][0]
                    row = dict(arm=arm, light=name, random=random, cap=cap) | mass_errors(name, p.home + shift, p.home)
                    if arm != "classic":
                        row |= {k: float(np.mean([x[k] for x in s.trace])) for k in ("uphill", "off_plane", "common_drift")}
                    rows.append(row)
    stage("known", rows)

    # 3. The same planar problem turned in cloth space. A method for photons should not care.
    flat = run(tune[0], step("nedo", rho), (T,))[T]
    size = np.sqrt((flat[0]**2).sum(1).mean()) + 1e-30
    turned = {"floor": dict(remaining=flat[1], change=0.)}
    for name, b in BASES.items():
        shift, e = run(tune[0], step("nedo", rho, basis=b), (T,))[T]
        turned[name] = dict(remaining=e, change=float(np.sqrt(((shift - flat[0])**2).sum(1).mean()) / size))
    stage("orientation", dict(turned=turned, sensitive=max(x["change"] for x in turned.values()) > .1))

    passed = chosen["equal_steps"], chosen["useful"]
    if not passed[1]:
        verdict = "transfers per step, but cheap relaxation does better" if passed[0] else "no transfer benefit"
        stage("verdict", f"STOP: {verdict} on the tuning energy")
        if not everything:
            return

    # 4. Fresh scenes: energy at the chosen iteration, and images with everything picked on the tuning scenes.
    refs = [base.reference(p.scene, ph.FRAME) for p in tune]
    gm = lambda shifts, k: np.mean([.5 * np.log(e["smape"] * e["nrmse"]) for e in
                                    (base.errors(ph.image(p, s, k), r) for p, s, r in zip(tune, shifts, refs))])
    look = {"still": min(((gm([np.zeros_like(p.home) for p in tune], k), None, 0, i) for i, k in enumerate(KERNELS)), key=lambda x: x[0])}
    for a, all_ in paths.items():
        look[a] = min(((gm([r[t][0] for r in scenes], k), o, t, i) for o, scenes in enumerate(all_) for t in MARKS
                       for i, k in enumerate(KERNELS)), key=lambda x: x[0])
    look["raw"] = look["no_graph"] = look["nedo"]
    images, fresh = {a: [] for a in look}, {a: {t: [] for t in MARKS} for a in OPTIONS}
    for scene in FRESH:
        p = water(*scene)
        ref = base.reference(p.scene, ph.FRAME)
        fold = base.Folds(ref)
        for a in OPTIONS:
            for o in {pick[a][t] for t in MARKS}:
                r = run(p, step(a, OPTIONS[a][o]), MARKS)
                for t in MARKS:
                    if pick[a][t] == o:
                        fresh[a][t].append(float(np.log(r[t][1] + 1e-12)))
        for a, (_, o, t, i) in look.items():
            option = None if o is None else OPTIONS["nedo" if a in ("raw", "no_graph") else a][o]
            shift = np.zeros_like(p.home) if option is None else run(p, step(a, option), (t,))[t][0]
            images[a].append(dict(scene=scene, photons=len(p.home)) | score(p, ref, fold, shift, KERNELS[i]))
    checks = energy_rules(fresh, T)
    stage("fresh_energy", dict(rules=checks, remaining={a: {t: np.exp(v).tolist() for t, v in x.items()} for a, x in fresh.items()}))
    look = {a: dict(option=None if o is None else OPTIONS["nedo" if a in ("raw", "no_graph") else a][o], iterations=t, kernel=KERNELS[i])
            for a, (_, o, t, i) in look.items()}
    im = image_rules(images)
    stage("fresh_images", dict(settings=look, rules=im, rows=images))
    if passed[1]:
        ok = checks["useful"] and all(im.values()) and known_rules(result["known"])
        stage("verdict", "CONTINUE: worth a cost study" if ok else "STOP: fails on fresh scenes, images or known answers")


if __name__ == "__main__":
    main(float(sys.argv[1]), "--all" in sys.argv)

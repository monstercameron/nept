"""Stages of the sliding-sample study. Nothing runs on import.

  python run.py tune   --part 0/8     dev split; every method gets 12 settings
  python run.py choose                write tuned.json from the tune parts
  python run.py audit  --part 0/4     does spring energy track light error? (dev)
  python run.py test   --part 0/8     held-out splits, frozen settings
  python run.py resolution            is 384-pixel scoring fine enough? (dev)
  python run.py time                  time per frame; run with nothing else running
  python run.py report                tables for the decisions in README.md

Parts share nothing and can run side by side. Do not take timings from parts.
Add another researcher's methods with --extra module:function; the function returns
a list of new method objects.
"""
import argparse
import hashlib
import importlib
import itertools
import json
import math
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import bench
from sliding import (DEFAULTS, MONITOR, Fixed, Settings, Sliding, blur, spring_energy,
                     spring_weights, steepness)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TUNED = HERE / "tuned.json"
TEST_SPLITS = ("test_seen", "test_shape", "test_motion", "test_both")
REPEATS = {"test_seen": 1, "test_shape": 1, "test_motion": 2, "test_both": 2}   # 52 scenes


def code_hash(*names):
    digest = hashlib.sha256()
    for name in names:
        digest.update((HERE / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()[:16]


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save(name, data):
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{name}.json"
    path.write_text(json.dumps(clean(data)) + "\n", encoding="utf-8")
    print("wrote", path)


def load_parts(stage, code):
    """All parts of a stage. Refuses missing parts or a mix of code versions."""
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob(f"{stage}-*of*.json"))]
    if not parts:
        raise SystemExit(f"no {stage} results")
    if {p["code"] for p in parts} != {code}:
        raise SystemExit(f"{stage} results come from other code; rerun them")
    counts = {p["parts"] for p in parts}
    if len(counts) != 1 or sorted(p["part"] for p in parts) != list(range(counts.pop())):
        raise SystemExit(f"{stage} parts are incomplete or mixed")
    return [row for p in parts for row in p["rows"]]


def compact(result):
    """Keep per-scene numbers and the error series; drop the per-frame records."""
    return {k: v for k, v in result.items() if k != "frames"}


# ---------------------------------------------------------------- tune

def grid(name):
    """Twelve settings for every method, so none is tuned harder than another."""
    base = DEFAULTS[name]
    if base.predict:
        third = [dict(hedge=0.0), dict(hedge=0.5)]
    elif base.solver == "plain":
        third = [dict(momentum=0.6), dict(momentum=0.9)]
    else:
        third = [dict(solver="multiscale"), dict(solver="jacobi_cg")]
    return [replace(base, contrast=c, blur=b, **extra)
            for c, b, extra in itertools.product((4.0, 8.0, 16.0), (1, 3), third)]


def tune(part, parts):
    rows = []
    for index in range(bench.scene_count("dev"))[part::parts]:
        scene = bench.make_scene("dev", index)
        refs = bench.References(scene, 256)
        for name in DEFAULTS:
            for k, settings in enumerate(grid(name)):
                result = bench.run_method(Sliding(name, settings), scene, refs=refs, res=256,
                                          lags=False)
                rows.append({"scene": scene.name, "method": name, "setting": k,
                             "rel_l1": result["summary"]["rel_l1"]})
    save(f"tune-{part}of{parts}", {"part": part, "parts": parts, "rows": rows,
                                   "code": code_hash("bench.py", "sliding.py")})


def choose():
    code = code_hash("bench.py", "sliding.py")
    rows = load_parts("tune", code)
    chosen = {}
    for name in DEFAULTS:
        options = grid(name)
        errors = [float(np.mean([r["rel_l1"] for r in rows
                                 if r["method"] == name and r["setting"] == k]))
                  for k in range(len(options))]
        best = int(np.argmin(errors))
        chosen[name] = {"settings": asdict(options[best]), "dev_rel_l1": errors[best],
                        "dev_all": errors}
        print(f"{name:18s} {100 * errors[best]:.3f}%  {options[best]}")
    TUNED.write_text(json.dumps({"code": code, "methods": chosen}, indent=1) + "\n",
                     encoding="utf-8")


def tuned():
    if not TUNED.exists():
        raise SystemExit("no tuned.json; run tune and choose first")
    data = json.loads(TUNED.read_text(encoding="utf-8"))
    if data["code"] != code_hash("bench.py", "sliding.py"):
        raise SystemExit("tuned.json comes from other code; tune again")
    return {name: Settings(**entry["settings"]) for name, entry in data["methods"].items()}


# ---------------------------------------------------------------- methods

def candidates(extra=()):
    chosen = tuned()
    methods = [Fixed()] + [Sliding(name, s) for name, s in chosen.items()]
    # Limits of the same spring energy. Reported, never ranked as 5-step methods.
    predict = chosen["slide_predict_5"]
    methods += [Sliding("slide_predict_40", replace(predict, steps=40)),
                Sliding("slide_current_5", replace(predict, predict=False, current=True)),
                Sliding("slide_current_40", replace(predict, predict=False, current=True, steps=40))]
    for spec in extra:
        module, function = spec.split(":")
        methods += getattr(importlib.import_module(module), function)()
    return methods


def test_scenes():
    return [(split, i) for split in TEST_SPLITS
            for i in range(bench.scene_count(split, REPEATS[split]))]


def result_code(extra):
    return code_hash("bench.py", "sliding.py", "tuned.json",
                     *(spec.split(":")[0] + ".py" for spec in extra))


def test(part, parts, extra):
    rows = []
    for split, index in test_scenes()[part::parts]:
        scene = bench.make_scene(split, index)
        refs = bench.References(scene)
        for method in candidates(extra):
            rows.append(compact(bench.run_method(method, scene, refs=refs)))
        # What a denser fixed lattice would need for the same error.
        for side in (64, 96):
            rows.append(compact(bench.run_method(Fixed(side), scene, budget=side * side,
                                                 refs=refs, lags=False)))
    save(f"test-{part}of{parts}", {"part": part, "parts": parts, "rows": rows,
                                   "code": result_code(extra)})


def timing(extra):
    """Alone, one scene at a time, method order reversed on the second pass."""
    rows = []
    scenes = [bench.make_scene("dev", i) for i in (2, 3)]
    for order in (1, -1):
        for scene in scenes:
            refs = bench.References(scene, 128)
            for method in candidates(extra)[::order]:
                if method.name == "slide_plain_150" and order < 0:
                    continue
                s = bench.run_method(method, scene, refs=refs, res=128, lags=False)["summary"]
                rows.append({"scene": scene.name, "method": method.name,
                             "method_ms": s["method_ms"], "query_ms": s["query_ms"]})
    save("time", {"rows": rows, "code": result_code(extra)})


def resolution():
    """Scoring error against 1,152 pixels, on the thinnest triangles we make."""
    chosen = tuned()
    for index in (2, 3, 8):
        scene = bench.make_scene("dev", index)
        for method in (Fixed(), Sliding("slide_predict_5", chosen["slide_predict_5"])):
            kept = {}
            bench.run_method(method, scene, res=64, lags=False,
                             watch=lambda frame, out: kept.__setitem__(frame, out))
            errors = {}
            for res in (256, bench.RES, 1152):
                refs = bench.References(scene, res)
                errors[res] = np.mean([bench.score_frame(refs, f, kept[f], lags=False)[0]["rel_l1"]
                                       for f in (12, 20, 32, 44)])
            print(scene.name, method.name, {r: f"{100 * e:.4f}%" for r, e in errors.items()})


# ---------------------------------------------------------------- energy audit

AUDIT_STEPS = (0, 1, 2, 3, 5, 8, 12, 20, 40, 80, 150)
AUDIT_FRAMES = (12, 24, 29, 40)


def rank_correlation(a, b):
    ranks = [np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float) for v in (a, b)]
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(*ranks)[0, 1])


def audit(part, parts):
    """Light error, spring energy and force after each step, with current light.

    This looks at current light for scoring only; the audited method does not.
    energy_now repeats the energy with a monitor from current light. It separates
    a stale monitor from an energy that favours the wrong placement.
    """
    chosen = tuned()
    methods = [("slide_plain_150", chosen["slide_plain_150"]),
               ("slide_predict_40", replace(chosen["slide_predict_5"], steps=40))]
    rows = []
    for index in range(bench.scene_count("dev"))[part::parts]:
        scene = bench.make_scene("dev", index)
        refs = bench.References(scene)
        for name, settings in methods:
            method = Sliding(name, settings)
            states = {}

            def trace(frame, step, x, wh, wv, force):
                if frame not in AUDIT_FRAMES or step not in AUDIT_STEPS:
                    return
                if frame not in states:
                    points = bench.pixel_centers(MONITOR)
                    now = scene.light(frame, points).reshape(MONITOR, MONITOR)
                    now = 1 + (settings.contrast - 1) * blur(steepness(now), settings.blur)
                    states[frame] = {"now": now, "steps": []}
                xy = x.reshape(-1, 2)
                index_, weights = bench.rasterize(xy, method.tri, refs.res)
                image = bench.interpolate(index_, weights, method.tri, scene.light(frame, xy))
                truth = refs(frame)[0]
                states[frame]["steps"].append({
                    "step": step,
                    "rel_l1": float(np.abs(image - truth).mean() / truth.mean()),
                    "energy": spring_energy(x, wh, wv),
                    "energy_now": spring_energy(x, *spring_weights(states[frame]["now"], x)),
                    "force": float(np.sqrt((force ** 2).sum()))})

            method.trace = trace
            bench.run_method(method, scene, res=64, lags=False)
            for frame, state in states.items():
                steps = state["steps"]
                error = [s["rel_l1"] for s in steps]
                best = int(np.argmin(error))
                rows.append({
                    "scene": scene.name, "motion": scene.motion, "soft": scene.soft,
                    "method": name, "frame": frame, "steps": steps,
                    "best_step": steps[best]["step"],
                    "regret": error[-1] / error[best] - 1,
                    **{key + "_rank": rank_correlation([s[key] for s in steps], error)
                       for key in ("energy", "energy_now", "force")}})
    save(f"audit-{part}of{parts}", {"part": part, "parts": parts, "rows": rows,
                                    "code": code_hash("bench.py", "sliding.py", "tuned.json")})


# ---------------------------------------------------------------- report

def describe(ratio):
    if ratio is None:
        return "-"
    return (f"{ratio['ratio']:.3f} [{ratio['low']:.3f}, {ratio['high']:.3f}]"
            f" ({ratio['wins']}/{ratio['scenes']})")


def table(rows, title):
    print(f"\n### {title}\n")
    print("| Method | Light error % | Against fixed [95%] (wins) | Edge % | Swept % | Flicker % "
          "| Image lag | Placement lag | Settle |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    names = list(dict.fromkeys(r["method"] for r in rows))
    for name in names:
        mine = [r["summary"] for r in rows if r["method"] == name]

        def mean(key, scale=1.0):
            values = [s[key] for s in mine if s[key] is not None]
            return f"{scale * np.mean(values):.3f}" if values else "-"

        mark = " (sees current light)" if any(r["privileged"] for r in rows if r["method"] == name) else ""
        print(f"| {name}{mark} | {mean('rel_l1', 100)} | "
              f"{describe(bench.paired_ratio(rows, name, 'fixed'))} | {mean('edge_l1', 100)} | "
              f"{mean('swept_l1', 100)} | {mean('flicker', 100)} | {mean('image_lag')} | "
              f"{mean('placement_lag')} | {mean('settle')} |")


def report(extra):
    rows = load_parts("test", result_code(extra))
    table([r for r in rows if not r["soft"] and r["motion"] != "still"],
          "Main comparison: hard edges, moving scenes")
    table(rows, "All held-out scenes")
    for soft in (False, True):
        table([r for r in rows if r["soft"] == soft], "Penumbra" if soft else "Hard edges")
    for split in TEST_SPLITS:
        table([r for r in rows if r["scene"].startswith(split + "/")], split)
    for motion in bench.SEEN_MOTIONS + bench.UNSEEN_MOTIONS:
        table([r for r in rows if r["motion"] == motion], motion)
    if (OUT / "time.json").exists():
        data = json.loads((OUT / "time.json").read_text(encoding="utf-8"))
        if data["code"] == result_code(extra):
            print("\n### Median time per frame, NumPy on CPU\n\n| Method | Method ms | Query ms |\n|---|---:|---:|")
            for name in dict.fromkeys(r["method"] for r in data["rows"]):
                mine = [r for r in data["rows"] if r["method"] == name]
                print(f"| {name} | {np.median([r['method_ms'] for r in mine]):.2f} | "
                      f"{np.median([r['query_ms'] for r in mine]):.2f} |")
    if list(OUT.glob("audit-*of*.json")):
        audits = load_parts("audit", code_hash("bench.py", "sliding.py", "tuned.json"))
        print("\n### Does energy track error? Dev scenes, medians over frames\n")
        print("| Method | Edges | Energy rank | Energy with current light | Force rank "
              "| Best step | Regret of last step % |\n|---|---|---:|---:|---:|---:|---:|")
        for name, soft in itertools.product(dict.fromkeys(r["method"] for r in audits), (False, True)):
            mine = [r for r in audits if r["method"] == name and r["soft"] == soft]

            def middle(key, scale=1.0):
                values = [r[key] for r in mine if r[key] is not None]
                return f"{scale * np.median(values):.2f}" if values else "-"

            print(f"| {name} | {'penumbra' if soft else 'hard'} | {middle('energy_rank')} | "
                  f"{middle('energy_now_rank')} | {middle('force_rank')} | {middle('best_step')} | "
                  f"{middle('regret', 100)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "choose", "audit", "test",
                                          "resolution", "time", "report"))
    parser.add_argument("--part", default="0/1")
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()
    part, parts = map(int, args.part.split("/"))
    if not 0 <= part < parts:
        parser.error("--part must be i/n with 0 <= i < n")
    if args.stage == "tune":
        tune(part, parts)
    elif args.stage == "choose":
        choose()
    elif args.stage == "audit":
        audit(part, parts)
    elif args.stage == "test":
        test(part, parts, args.extra)
    elif args.stage == "resolution":
        resolution()
    elif args.stage == "time":
        timing(args.extra)
    else:
        report(args.extra)


if __name__ == "__main__":
    main()

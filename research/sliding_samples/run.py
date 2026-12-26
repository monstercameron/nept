"""Stages of the sliding-sample study. Nothing runs on import.

  python run.py tune                  dev scenes 0-13; every method gets 12 settings
  python run.py choose                write tuned.json from the tuning results
  python run.py dev                   dev scenes 14-41, which tuning never saw
  python run.py audit                 does spring energy track light error? (dev)
  python run.py test                  held-out splits, frozen settings
  python run.py resolution            does pixel count change the sliding scores? (dev)
  python run.py time                  time per frame; run with nothing else running
  python run.py report dev|test       tables for the decisions in README.md

--workers sets the processes for one stage; all are joined before it returns.
Each finished task is saved in scratch/partial, so a stopped stage resumes.
Do not take timings from a stage with workers.
Add another researcher's methods with --extra module:function; the function returns
a list of new method objects. The module may sit in a folder named in PYTHONPATH.
"""
import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import multiprocessing
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

import bench
from sliding import (DEFAULTS, MONITOR, Fixed, Settings, Sliding, blur, relax,
                     spring_energy, spring_weights, steepness)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
TUNED = HERE / "tuned.json"
WORKERS = 8
# Every dev and test score uses this many pixels, for every method. 256 and 384 line
# up with the lattices of the adding-points method and misstate its error.
SCORE_RES = 457
RIVAL = "adaptive_reuse"             # fixed by that study before this comparison
SAME_INFORMATION = "adaptive_history"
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


def load(stage, code):
    """Rows of a stage. Refuses results made by other code."""
    path = OUT / f"{stage}.json"
    if not path.exists():
        raise SystemExit(f"no {stage} results")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["code"] != code:
        raise SystemExit(f"{stage} results come from other code; rerun them")
    return data["rows"]


def sweep(stage, function, tasks, workers, code):
    """Run independent tasks in worker processes and save them in task order."""
    start = time.time()
    partial = HERE / "scratch" / "partial" / f"{stage}-{code}"
    partial.mkdir(parents=True, exist_ok=True)
    done = {}
    for k in range(len(tasks)):
        path = partial / f"{k}.json"
        if path.exists():
            done[k] = json.loads(path.read_text(encoding="utf-8"))
    print(f"{stage}: {len(done)}/{len(tasks)} tasks already done", flush=True)
    jobs = [(k, function, task) for k, task in enumerate(tasks) if k not in done]
    if jobs:
        with multiprocessing.Pool(min(workers, len(jobs))) as pool:
            for k, rows in pool.imap_unordered(_call, jobs, chunksize=1):
                done[k] = clean(rows)
                draft = partial / f"{k}.tmp"
                draft.write_text(json.dumps(done[k]), encoding="utf-8")
                draft.replace(partial / f"{k}.json")
                print(f"{stage}: {len(done)}/{len(tasks)} tasks, {time.time() - start:.0f} s", flush=True)
            pool.close()
            pool.join()
    save(stage, {"rows": [row for k in range(len(tasks)) for row in done[k]], "code": code})


def _call(job):
    k, function, task = job
    return k, function(*task)


def compact(result):
    """Keep per-scene numbers and the error series; drop the per-frame records."""
    kept = {k: v for k, v in result.items() if k != "frames"}
    kept["max_vertices"] = max(row["vertices"] for row in result["frames"])
    return kept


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


def tune_task(name, index):
    scene = bench.make_scene("dev", index)
    refs = bench.References(scene, 256)
    rows = []
    for k, settings in enumerate(grid(name)):
        result = bench.run_method(Sliding(name, settings), scene, refs=refs, res=256, lags=False)
        rows.append({"scene": scene.name, "method": name, "setting": k,
                     "rel_l1": result["summary"]["rel_l1"]})
    return rows


def tune(workers):
    # Slowest methods first keeps the workers busy to the end.
    names = sorted(DEFAULTS, key=lambda name: -DEFAULTS[name].steps)
    tasks = [(name, i) for name in names for i in range(bench.scene_count("dev"))]
    sweep("tune", tune_task, tasks, workers, code_hash("bench.py", "sliding.py"))


def choose():
    code = code_hash("bench.py", "sliding.py")
    rows = load("tune", code)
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
    """Hash of everything that decides a result: code, settings and scoring pixels."""
    files = ["bench.py", "sliding.py", "tuned.json"]
    for spec in extra:
        name = spec.split(":")[0]
        found = importlib.util.find_spec(name)
        if found is None:
            raise SystemExit(f"cannot find module {name}; add its folder to PYTHONPATH")
        path = Path(found.origin)
        files.append(path)
        settings = path.with_name(f"{name}_tuned.json")
        if settings.exists():
            files.append(settings)
    return hashlib.sha256(f"{code_hash(*files)} res={SCORE_RES}".encode()).hexdigest()[:16]


def dev_scenes():
    """Dev motions and shapes with seeds that tuning did not use."""
    count = bench.scene_count("dev")
    return [("dev", i) for i in range(count, 3 * count)]


def evaluate_task(split, index, extra):
    scene = bench.make_scene(split, index)
    refs = bench.References(scene, SCORE_RES)
    rows = [compact(bench.run_method(method, scene, res=SCORE_RES, refs=refs))
            for method in candidates(extra)]
    # What a denser fixed lattice would need for the same error.
    for side in (64, 96):
        rows.append(compact(bench.run_method(Fixed(side), scene, res=SCORE_RES, budget=side * side,
                                             refs=refs, lags=False)))
    return rows


def evaluate(stage, workers, extra):
    scenes = dev_scenes() if stage == "dev" else test_scenes()
    sweep(stage, evaluate_task, [(split, i, extra) for split, i in scenes], workers,
          result_code(extra))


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


def resolution_task(index, name):
    """Light error of the same nets, scored at rising pixel counts."""
    scene = bench.make_scene("dev", index)
    method = Fixed() if name == "fixed" else Sliding(name, tuned()[name])
    kept = {}
    bench.run_method(method, scene, res=64, lags=False,
                     watch=lambda frame, out: kept.__setitem__(frame, out))
    row = {"scene": scene.name, "soft": scene.soft, "method": name}
    for res in (256, bench.RES, 1152):
        errors = []
        for frame in (12, 20, 32, 44):
            out = kept[frame]
            truth = scene.light(frame, bench.pixel_centers(res))
            image = bench.interpolate(*bench.rasterize(out.xy, out.tri, res), out.tri, out.values)
            errors.append(np.abs(image - truth).mean() / truth.mean())
        row[str(res)] = float(np.mean(errors))
    print(scene.name, name, {k: f"{100 * v:.4f}%" for k, v in row.items() if k.isdigit()}, flush=True)
    return [row]


def resolution(workers):
    sweep("resolution", resolution_task,
          [(i, name) for i in (2, 3, 8, 9) for name in ("fixed", "slide_predict_5")], workers,
          code_hash("bench.py", "sliding.py", "tuned.json"))


# ---------------------------------------------------------------- energy audit

AUDIT_STEPS = (0, 1, 2, 3, 5, 8, 12, 20, 40, 80, 150)
AUDIT_FRAMES = (12, 24, 29, 40)


def rank_correlation(a, b):
    ranks = [np.argsort(np.argsort(v, kind="stable"), kind="stable").astype(float) for v in (a, b)]
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(np.corrcoef(*ranks)[0, 1])


def audit_task(index):
    """Light error, spring energy and force after each step, with current light.

    This looks at current light for scoring only; the audited method does not.
    energy_now repeats the energy with a monitor from current light. It separates
    a stale monitor from an energy that favours the wrong placement.
    Energy need not fall toward the solved net, because stiffness changes as points
    move. `left` is the distance to that net, in cells.
    """
    chosen = tuned()
    methods = [("slide_plain_150", chosen["slide_plain_150"]),
               ("slide_predict_40", replace(chosen["slide_predict_5"], steps=40))]
    rows = []
    scene = bench.make_scene("dev", index)
    refs = bench.References(scene)
    for name, settings in methods:
        method = Sliding(name, settings)
        states = {}

        def trace(frame, monitor, step, x, wh, wv, force):
            if frame not in AUDIT_FRAMES or step not in AUDIT_STEPS:
                return
            if frame not in states:
                points = bench.pixel_centers(MONITOR)
                now = scene.light(frame, points).reshape(MONITOR, MONITOR)
                now = 1 + (settings.contrast - 1) * blur(steepness(now), settings.blur)
                solved, _ = relax(x, method.tri, monitor,
                                  replace(settings, steps=100, solver="multiscale"))
                states[frame] = {"now": now, "solved": solved, "steps": []}
            state = states[frame]
            xy = x.reshape(-1, 2)
            index_, weights = bench.rasterize(xy, method.tri, refs.res)
            image = bench.interpolate(index_, weights, method.tri, scene.light(frame, xy))
            truth = refs(frame)[0]
            state["steps"].append({
                "step": step,
                "rel_l1": float(np.abs(image - truth).mean() / truth.mean()),
                "energy": spring_energy(x, wh, wv),
                "energy_now": spring_energy(x, *spring_weights(state["now"], x)),
                "force": float(np.sqrt((force ** 2).sum())),
                "left": float(np.sqrt(((x - state["solved"]) ** 2).sum(2).mean()) / bench.CELL)})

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
                   for key in ("energy", "energy_now", "force", "left")}})
    return rows


def audit(workers):
    sweep("audit", audit_task, [(i,) for i in range(bench.scene_count("dev"))], workers,
          code_hash("bench.py", "sliding.py", "tuned.json"))


# ---------------------------------------------------------------- report

def describe(ratio):
    if ratio is None:
        return "-"
    return (f"{ratio['ratio']:.3f} [{ratio['low']:.3f}, {ratio['high']:.3f}]"
            f" ({ratio['wins']}/{ratio['scenes']})")


def table(rows, title):
    print(f"\n### {title}\n")
    print("| Method | Light error % | Against fixed [95%] (wins) | Edge % | Swept % | Flicker % "
          "| Image lag | Placement lag | Settle | Query calls |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    names = list(dict.fromkeys(r["method"] for r in rows))
    for name in names:
        mine = [r["summary"] for r in rows if r["method"] == name]

        def mean(key, scale=1.0, source=mine):
            values = [s[key] for s in source if s[key] is not None]
            return f"{scale * np.mean(values):.3f}" if values else "-"

        # An empty field is easy to draw, so placement lag misleads for these two.
        steady = [r["summary"] for r in rows
                  if r["method"] == name and r["motion"] not in ("appear", "vanish")]
        mark = " (sees current light)" if any(r["privileged"] for r in rows if r["method"] == name) else ""
        print(f"| {name}{mark} | {mean('rel_l1', 100)} | "
              f"{describe(bench.paired_ratio(rows, name, 'fixed'))} | {mean('edge_l1', 100)} | "
              f"{mean('swept_l1', 100)} | {mean('flicker', 100)} | {mean('image_lag')} | "
              f"{mean('placement_lag', source=steady)} | {mean('settle')} | {mean('query_calls')} |")


def rivals(rows):
    """Paired error ratios of the causal sliding methods against adding points."""
    present = {r["method"] for r in rows}
    if not {RIVAL, SAME_INFORMATION} <= present:
        return
    groups = {
        "Hard, moving (main)": lambda r: not r["soft"] and r["motion"] != "still",
        "Penumbra, moving": lambda r: r["soft"] and r["motion"] != "still",
        "Still": lambda r: r["motion"] == "still",
        "All": lambda r: True,
    }
    names = [*DEFAULTS, "slide_predict_40"]
    for against in (RIVAL, SAME_INFORMATION):
        print(f"\n### Sliding against {against}: error ratio [95%] (sliding wins). Below 1, sliding is better\n")
        print("| Method | " + " | ".join(groups) + " |\n|---|" + "---|" * len(groups))
        for name in names + [n for n in (RIVAL, SAME_INFORMATION) if n != against]:
            print(f"| {name} | " + " | ".join(
                describe(bench.paired_ratio([r for r in rows if keep(r)], name, against))
                for keep in groups.values()) + " |")


def events(rows):
    """Error in the six frames from each event, with lag for appear and vanish apart."""
    motions = [m for m in bench.EVENT_MOTIONS if any(r["motion"] == m for r in rows)]
    print("\n### Light error % in the six frames from the event\n")
    print("| Method | " + " | ".join(motions) + " | Placement lag, appear | Placement lag, vanish |")
    print("|---|" + "---:|" * (len(motions) + 2))
    for name in dict.fromkeys(r["method"] for r in rows):
        def mean(motion, key, scale):
            values = [r["summary"][key] for r in rows if r["method"] == name
                      and r["motion"] == motion and r["summary"][key] is not None]
            return f"{scale * np.mean(values):.3f}" if values else "-"

        print(f"| {name} | " + " | ".join(mean(m, "after_event_l1", 100) for m in motions)
              + f" | {mean('appear', 'placement_lag', 1)} | {mean('vanish', 'placement_lag', 1)} |")


def budgets(rows):
    print("\n### Light use\n\n| Method | Limit per frame | Most in a frame | Mean per frame "
          "| Free points seen | Query calls | Most vertices |\n|---|---:|---:|---:|---:|---:|---:|")
    for name in dict.fromkeys(r["method"] for r in rows):
        mine = [r for r in rows if r["method"] == name]
        s = [r["summary"] for r in mine]
        print(f"| {name} | {mine[0]['budget']} | {max(v['max_queries'] for v in s)} | "
              f"{np.mean([v['total_queries'] for v in s]) / bench.FRAMES:.0f} | "
              f"{max(v['oracle_points'] for v in s)} | {np.mean([v['query_calls'] for v in s]):.1f} | "
              f"{max(r['max_vertices'] for r in mine)} |")


def report(stage, extra):
    rows = load(stage, result_code(extra))
    if {r["res"] for r in rows} != {SCORE_RES}:
        raise SystemExit(f"scores must all use {SCORE_RES} pixels")
    print(f"{len({r['scene'] for r in rows})} scenes, {SCORE_RES} x {SCORE_RES} scoring pixels")
    rivals(rows)
    events(rows)
    budgets(rows)
    table([r for r in rows if not r["soft"] and r["motion"] != "still"],
          "Main comparison: hard edges, moving scenes")
    table(rows, f"All {stage} scenes")
    for soft in (False, True):
        table([r for r in rows if r["soft"] == soft], "Penumbra" if soft else "Hard edges")
    for split in TEST_SPLITS if stage == "test" else ():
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
    if (OUT / "audit.json").exists():
        audits = load("audit", code_hash("bench.py", "sliding.py", "tuned.json"))
        print("\n### Does energy track error? Dev scenes, medians over frames\n")
        print("| Method | Edges | Energy rank | Energy with current light | Force rank "
              "| Distance rank | Best step | Regret of last step % |\n|---|---|---:|---:|---:|---:|---:|---:|")
        for name, soft in itertools.product(dict.fromkeys(r["method"] for r in audits), (False, True)):
            mine = [r for r in audits if r["method"] == name and r["soft"] == soft]

            def middle(key, scale=1.0):
                values = [r[key] for r in mine if r[key] is not None]
                return f"{scale * np.median(values):.2f}" if values else "-"

            print(f"| {name} | {'penumbra' if soft else 'hard'} | {middle('energy_rank')} | "
                  f"{middle('energy_now_rank')} | {middle('force_rank')} | {middle('left_rank')} | {middle('best_step')} | "
                  f"{middle('regret', 100)} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "choose", "dev", "audit", "test",
                                          "resolution", "time", "report"))
    parser.add_argument("of", nargs="?", choices=("dev", "test"), default="dev",
                        help="which results to report")
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--extra", action="append", default=[])
    args = parser.parse_args()
    if args.stage == "tune":
        tune(args.workers)
    elif args.stage == "choose":
        choose()
    elif args.stage == "audit":
        audit(args.workers)
    elif args.stage in ("dev", "test"):
        evaluate(args.stage, args.workers, args.extra)
    elif args.stage == "resolution":
        resolution(args.workers)
    elif args.stage == "time":
        timing(args.extra)
    else:
        report(args.of, args.extra)


if __name__ == "__main__":
    main()

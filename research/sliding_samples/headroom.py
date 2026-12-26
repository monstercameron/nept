"""Dev-only diagnostics. How much room is there, and is the spring target the limit?

  python headroom.py limits     fixed points and nearly solved nets, beside tune.json
  python headroom.py direct     place points straight on image error, in one frame

These are not candidates and never touch the test splits. `direct` sees current light.
"""
import argparse
import json
import multiprocessing
from dataclasses import replace

import numpy as np

import bench
from run import OUT, WORKERS, clean, code_hash, tuned
from sliding import (MAX_EDGE, MIN_WIDTH, MONITOR, Fixed, Sliding, blur, relax,
                     steepness, triangle_limits)

CODE = ("bench.py", "sliding.py", "tuned.json", "headroom.py")


def limit_methods():
    chosen = tuned()
    predict, plain = chosen["slide_predict_5"], chosen["slide_multi_5"]
    methods = [Fixed(), Fixed(64), Fixed(96)]
    for name, settings in (
            ("slide_multi_40", replace(plain, solver="multiscale", steps=40)),
            ("slide_predict_40", replace(predict, steps=40)),
            ("slide_current_5", replace(predict, predict=False, current=True)),
            ("slide_current_40", replace(predict, predict=False, current=True, steps=40))):
        methods.append(Sliding(name, settings))
    return methods


def limits_task(index):
    """Same scenes and pixels as tuning, so these rows sit beside the tuned ones."""
    scene = bench.make_scene("dev", index)
    refs = bench.References(scene, 256)
    rows = []
    for method in limit_methods():
        result = bench.run_method(method, scene, res=256, budget=max(bench.BUDGET, method.side ** 2)
                                  if isinstance(method, Fixed) else bench.BUDGET, refs=refs, lags=False)
        rows.append({"scene": scene.name, "motion": scene.motion, "soft": scene.soft,
                     "method": method.name, **{k: result["summary"][k] for k in
                                               ("rel_l1", "after_event_l1", "edge_l1", "swept_l1")}})
    return rows


def show_limits(rows):
    kind = {r["scene"]: (r["motion"], r["soft"]) for r in rows}
    chosen = json.loads((OUT.parent / "tuned.json").read_text(encoding="utf-8"))["methods"]
    best = {name: int(np.argmin(entry["dev_all"])) for name, entry in chosen.items()}
    tune = json.loads((OUT / "tune.json").read_text(encoding="utf-8"))
    if tune["code"] != code_hash("bench.py", "sliding.py"):
        raise SystemExit("tune.json comes from other code")
    table = {}
    for r in rows:
        table.setdefault(r["method"], {})[r["scene"]] = r["rel_l1"]
    for r in tune["rows"]:
        if r["setting"] == best[r["method"]]:
            table.setdefault(r["method"], {})[r["scene"]] = r["rel_l1"]
    groups = {
        "hard, moving": lambda m, s: not s and m != "still",
        "penumbra, moving": lambda m, s: s and m != "still",
        "still": lambda m, s: m == "still",
        "all": lambda m, s: True,
    }
    print("Light error % (ratio to fixed). Tuned rows are the best of 12 on these same scenes.\n")
    print("| Method | " + " | ".join(groups) + " |\n|---|" + "---:|" * len(groups))
    for name, errors in table.items():
        cells = []
        for keep in groups.values():
            scenes = [s for s, (m, soft) in kind.items() if keep(m, soft)]
            mine = np.mean([errors[s] for s in scenes])
            cells.append(f"{100 * mine:.3f} ({mine / np.mean([table['fixed'][s] for s in scenes]):.2f})")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print("\nHard edges by motion, ratio to fixed\n")
    hard = [(m, s) for s, (m, soft) in kind.items() if not soft]
    print("| Method | " + " | ".join(m for m, _ in hard) + " |\n|---|" + "---:|" * len(hard))
    for name, errors in table.items():
        print(f"| {name} | " + " | ".join(f"{errors[s] / table['fixed'][s]:.2f}" for _, s in hard) + " |")


# ---------------------------------------------------------------- direct placement

def picture(x, tri, light, res):
    xy = x.reshape(-1, 2)
    index, weights = bench.rasterize(xy, tri, res)
    return index, bench.interpolate(index, weights, tri, light(xy))


def descend(x, tri, light, truth, res, rounds, rng):
    """Move one point in four at a time; keep moves that cut error around the point.

    Points two apart share no triangle, and moving a point leaves the outline of its
    ring of triangles in place, so each local comparison covers the same pixels.
    """
    n = len(x)
    truth = truth.reshape(-1)

    def ring_error(y):
        index, image = picture(y, tri, light, res)
        per_triangle = np.bincount(index, np.abs(image - truth), len(tri))
        ring = np.zeros(n * n)
        for corner in range(3):
            ring += np.bincount(tri[:, corner], per_triangle, n * n)
        return ring.reshape(n, n)

    now = ring_error(x)
    for k in range(rounds):
        pick = np.zeros((n, n), bool)
        pick[(k // 2) % 2::2, k % 2::2] = True
        size = bench.CELL * rng.choice((.6, .25, .1, .04), (n, n, 1))
        move = rng.normal(size=x.shape) * size * pick[..., None]
        move[:, (0, -1), 0] = 0
        move[(0, -1), :, 1] = 0
        trial = np.clip(x + move, 0, 1)
        for _ in range(2):      # undoing a point can only repair its own ring
            width, edge = triangle_limits(trial.reshape(-1, 2), tri)
            bad = ~((width >= MIN_WIDTH) & (edge <= MAX_EDGE))
            undo = np.zeros(n * n, bool)
            undo[tri[bad]] = True
            trial = np.where((undo.reshape(n, n) & pick)[..., None], x, trial)
        after = ring_error(trial)
        x = np.where((pick & (after < now))[..., None], trial, x)
        now = ring_error(x)
    bench.check_mesh(x.reshape(-1, 2), tri)
    return x


def direct_task(index, frame, rounds):
    """Place on frame's light; score there and one frame later, on other pixels."""
    scene = bench.make_scene("dev", index)
    settings = tuned()["slide_multi_5"]
    tri = bench.lattice_triangles()
    start = bench.lattice()
    points = bench.pixel_centers(MONITOR)
    steep = steepness(scene.light(frame, points).reshape(MONITOR, MONITOR))
    monitor = 1 + (settings.contrast - 1) * blur(steep, settings.blur)
    spring, _ = relax(start, tri, monitor, replace(settings, solver="multiscale", steps=60))
    fit_res, score_res = 432, 512
    truth = scene.light(frame, bench.pixel_centers(fit_res))
    rng = np.random.default_rng(index)
    nets = {"fixed": start, "spring": spring}
    for name in ("fixed", "spring"):
        nets["direct from " + name] = descend(
            nets[name], tri, lambda xy: scene.light(frame, xy), truth, fit_res, rounds, rng)
    rows = []
    for later in (0, 1, 2):
        target = scene.light(frame + later, bench.pixel_centers(score_res))
        for name, x in nets.items():
            _, image = picture(x, tri, lambda xy: scene.light(frame + later, xy), score_res)
            rows.append({"scene": scene.name, "motion": scene.motion, "soft": scene.soft,
                         "net": name, "later": later,
                         "rel_l1": float(np.abs(image - target).mean() / target.mean())})
    return rows


def show_direct(rows):
    print("Light error %, points placed on one frame's light and scored 0, 1 or 2 frames later\n")
    print("| Edges | Net | same frame | 1 later | 2 later |\n|---|---|---:|---:|---:|")
    for soft in (False, True):
        mine = [r for r in rows if r["soft"] == soft]
        for net in dict.fromkeys(r["net"] for r in mine):
            print(f"| {'penumbra' if soft else 'hard'} | {net} | " + " | ".join(
                f"{100 * np.mean([r['rel_l1'] for r in mine if r['net'] == net and r['later'] == k]):.3f}"
                for k in (0, 1, 2)) + " |")


def _call(job):
    function, task = job
    return function(*task)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("limits", "direct"))
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--rounds", type=int, default=400)
    args = parser.parse_args()
    if args.stage == "limits":
        jobs = [(limits_task, (i,)) for i in range(bench.scene_count("dev"))]
    else:
        # Steady, accelerate, stop and reverse, hard then soft, before any event.
        jobs = [(direct_task, (i, 20, args.rounds)) for i in range(2, 10)]
    with multiprocessing.Pool(min(args.workers, len(jobs))) as pool:
        rows = [row for part in pool.map(_call, jobs, chunksize=1) for row in part]
        pool.close()
        pool.join()
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{args.stage}.json"
    path.write_text(json.dumps(clean({"rows": rows, "code": code_hash(*CODE)})) + "\n", encoding="utf-8")
    (show_limits if args.stage == "limits" else show_direct)(rows)


if __name__ == "__main__":
    main()

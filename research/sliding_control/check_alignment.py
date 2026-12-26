"""Does the scoring grid line up with the mesh? Scores the same frames of dev scenes on several pixel grids.

Mesh vertices lie on a regular lattice. If pixel centres fall on that lattice, the score reads samples back and
misses the error between them. 256 and 384 line up with some meshes; the other sizes are primes that do not.
"""
from dataclasses import replace
import json
import multiprocessing
from pathlib import Path

import numpy as np

import bench
from adaptive import DEFAULTS, Adaptive

SCENES, FRAMES, SIZES = (0, 2, 3, 4, 8, 12), (12, 20, 32, 44), (256, 384, 457, 601, 1021, 1423)
CASES = [("pilot", dict(base=b, power=p, explore=.02)) for b in (12, 16, 24) for p in (1., 2.)]


def task(index):
    scene, rows, kept = bench.make_scene("dev", index), [], {}
    for k, (mode, change) in enumerate(CASES):
        bench.run_method(Adaptive(mode, replace(DEFAULTS[mode], **change)), scene, res=64, lags=False,
                         watch=lambda f, out: kept.__setitem__((k, f), out) if f in FRAMES else None)
    for size in SIZES:
        refs = bench.References(scene, size)
        for k, (mode, change) in enumerate(CASES):
            error = np.mean([bench.score_frame(refs, f, kept[k, f], lags=False)[0]["rel_l1"] for f in FRAMES])
            rows.append(dict(scene=scene.name, method=mode, **change, size=size, rel_l1=float(error)))
    return rows


if __name__ == "__main__":
    with multiprocessing.Pool(6) as pool:
        rows = [row for part in pool.imap(task, SCENES) for row in part]
        pool.close()
        pool.join()
    out = Path(__file__).resolve().parent/"results"/"alignment.json"
    out.write_text(json.dumps(rows)+"\n", encoding="utf-8")
    print("pixels      ", *(f"{size:>8d}" for size in SIZES))
    for mode, c in CASES:
        means = [100*np.mean([r["rel_l1"] for r in rows if r["size"] == size and all(r[k] == c[k] for k in c)])
                 for size in SIZES]
        print(f"base {c['base']} power {c['power']:.0f}", *(f"{m:8.4f}" for m in means))

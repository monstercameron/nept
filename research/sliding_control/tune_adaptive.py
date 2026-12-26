"""Tune the adaptive controls on the dev split, by the rules of sliding_samples/run.py. Nothing runs on import.

    python tune_adaptive.py tune pilot      also reuse, history, oracle; writes results/tune-<method>.json
    python tune_adaptive.py choose          writes adaptive_tuned.json

Twelve settings per method, 457-pixel scoring (see check_alignment.py), lowest mean rel_l1 over the first 14 dev scenes, which are the ones
the sliding methods were tuned on. No other scene is opened. Workers are joined before the program returns.
"""
import argparse
from dataclasses import asdict
import json
import multiprocessing
from pathlib import Path
import tempfile
import time

import numpy as np

import bench
from adaptive import DEFAULTS, TUNED, Adaptive, code_hash, grid

OUT = Path(__file__).resolve().parent/"results"
RES = 457                                                         # a prime: its pixel centres do not fall on the mesh lattice
KEEP = ("rel_l1", "edge_l1", "swept_l1", "flicker", "method_ms", "query_calls", "batches", "max_queries")


class Drawn:
    """A scene that keeps the oracle's image of each frame in a file, since all twelve settings ask for the same one.

    The stored light is exact. Everything else goes to the scene itself.
    """

    def __init__(self, scene, folder, res):
        self.scene, self.count, self.done = scene, res**2, set()
        self.images = np.lib.format.open_memmap(Path(folder)/"images.npy", "w+", float, (bench.FRAMES, self.count))

    def __getattr__(self, name):
        return getattr(self.scene, name)

    def light(self, frame, xy):
        if len(xy) != self.count:
            return self.scene.light(frame, xy)
        if frame not in self.done:
            self.images[frame] = self.scene.light(frame, xy)
            self.done.add(frame)
        return np.array(self.images[frame])


def task(job):
    mode, index = job
    if mode != "oracle":
        return score(mode, bench.make_scene("dev", index))
    with tempfile.TemporaryDirectory() as folder:
        plain = bench.make_scene("dev", index)
        scene = Drawn(plain, folder, DEFAULTS[mode].oracle_res)
        rows = score(mode, scene)
        if index == 0:                                            # the stored images must not change a result
            again = bench.run_method(Adaptive(mode, grid(mode)[0]), plain, res=RES, lags=False)["summary"]["rel_l1"]
            if again != rows[0]["rel_l1"]:
                raise RuntimeError(f"stored images changed the result: {again} and {rows[0]['rel_l1']}")
        scene.images._mmap.close()                                # Windows cannot delete an open file
    return rows


def score(mode, scene):
    refs, rows = bench.References(scene, RES), []
    for k, settings in enumerate(grid(mode)):
        result = bench.run_method(Adaptive(mode, settings), scene, refs=refs, res=RES, lags=False)
        rows.append(dict(scene=scene.name, motion=scene.motion, soft=scene.soft, method=mode, setting=k,
                         vertices=max(f["vertices"] for f in result["frames"]),
                         **{key: result["summary"][key] for key in KEEP}))
    return rows


def tune(mode, workers):
    start, rows = time.time(), []
    jobs = [(mode, index) for index in range(bench.scene_count("dev"))]
    with multiprocessing.Pool(min(workers, len(jobs))) as pool:
        for done, part in enumerate(pool.imap(task, jobs, chunksize=1), 1):
            rows += part
            print(f"{mode}: {done}/{len(jobs)} scenes, {time.time()-start:.0f} s", flush=True)
        pool.close()
        pool.join()
    OUT.mkdir(exist_ok=True)
    path = OUT/f"tune-{mode}.json"
    path.write_text(json.dumps(dict(code=code_hash(), res=RES, workers=workers, rows=rows))+"\n", encoding="utf-8")
    print("wrote", path)


def choose():
    chosen = {}
    for mode in DEFAULTS:
        path = OUT/f"tune-{mode}.json"
        if not path.exists():
            raise SystemExit(f"no tuning results for {mode}")
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["code"] != code_hash() or data["res"] != RES:
            raise SystemExit(f"{path.name} comes from other code; tune again")
        options, errors = grid(mode), []
        for k in range(len(options)):
            mine = [r["rel_l1"] for r in data["rows"] if r["setting"] == k]
            if len(mine) != bench.scene_count("dev"):
                raise SystemExit(f"{mode} setting {k} has {len(mine)} scenes")
            errors.append(float(np.mean(mine)))
        best = int(np.argmin(errors))
        chosen[mode] = dict(settings=asdict(options[best]), dev_rel_l1=errors[best], dev_all=errors)
        print(f"{mode:8s} {100*errors[best]:.4f}%  (12 settings: {100*min(errors):.4f} to {100*max(errors):.4f})"
              f"  {options[best]}")
    rival = min((m for m in DEFAULTS if m != "oracle"), key=lambda m: chosen[m]["dev_rel_l1"])
    print(f"rival for the decision rule: adaptive_{rival}")
    TUNED.write_text(json.dumps(dict(code=code_hash(), rival=f"adaptive_{rival}", methods=chosen), indent=1)+"\n",
                     encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "choose"))
    parser.add_argument("method", nargs="?", choices=tuple(DEFAULTS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.stage == "choose":
        choose()
    elif args.method is None:
        parser.error("tune needs a method")
    else:
        tune(args.method, args.workers)

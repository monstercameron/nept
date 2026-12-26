"""Tune the adaptive controls on the dev split, by the rules of sliding_samples/run.py. Nothing runs on import.

    python tune_adaptive.py tune --part 0/14      parts 0 to 13, side by side
    python tune_adaptive.py choose                writes adaptive_tuned.json

Twelve settings per method, 256-pixel scoring, lowest mean rel_l1 over the 14 dev scenes. No other split is opened.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

import bench
from adaptive import DEFAULTS, TUNED, Adaptive, code_hash, grid

OUT = Path(__file__).resolve().parent/"results"


def tune(part, parts):
    rows = []
    jobs = [(index, mode) for mode in DEFAULTS for index in range(bench.scene_count("dev"))]
    for index, mode in jobs[part::parts]:
        scene = bench.make_scene("dev", index)
        refs = bench.References(scene, 256)
        for k, settings in enumerate(grid(mode)):
            s = bench.run_method(Adaptive(mode, settings), scene, refs=refs, res=256, lags=False)["summary"]
            rows.append(dict(scene=scene.name, method=mode, setting=k, rel_l1=s["rel_l1"], method_ms=s["method_ms"],
                             max_queries=s["max_queries"]))
    OUT.mkdir(exist_ok=True)
    path = OUT/f"tune-{part}of{parts}.json"
    path.write_text(json.dumps(dict(part=part, parts=parts, code=code_hash(), rows=rows))+"\n", encoding="utf-8")
    print("wrote", path)


def choose():
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("tune-*of*.json")]
    if {p["code"] for p in parts} != {code_hash()}:
        raise SystemExit("tune results are missing or come from other code")
    if len({p["parts"] for p in parts}) != 1 or sorted(p["part"] for p in parts) != list(range(parts[0]["parts"])):
        raise SystemExit("tune parts are incomplete or mixed")
    rows, chosen = [row for p in parts for row in p["rows"]], {}
    for mode in DEFAULTS:
        options, errors = grid(mode), []
        for k in range(len(options)):
            mine = [r["rel_l1"] for r in rows if r["method"] == mode and r["setting"] == k]
            if len(mine) != bench.scene_count("dev"):
                raise SystemExit(f"{mode} setting {k} has {len(mine)} scenes")
            errors.append(float(np.mean(mine)))
        best = int(np.argmin(errors))
        chosen[mode] = dict(settings=asdict(options[best]), dev_rel_l1=errors[best], dev_all=errors)
        print(f"{mode:8s} {100*errors[best]:.3f}%  {options[best]}")
    rival = min((m for m in DEFAULTS if m != "oracle"), key=lambda m: chosen[m]["dev_rel_l1"])
    print(f"rival for the decision rule: adaptive_{rival}")
    TUNED.write_text(json.dumps(dict(code=code_hash(), rival=f"adaptive_{rival}", methods=chosen), indent=1)+"\n",
                     encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tune", "choose"))
    parser.add_argument("--part", default="0/1")
    args = parser.parse_args()
    part, parts = map(int, args.part.split("/"))
    if not 0 <= part < parts:
        parser.error("--part must be i/n with 0 <= i < n")
    if args.stage == "tune":
        tune(part, parts)
    else:
        choose()

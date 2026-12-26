"""Tables of the report, read from results/. Needs no GPU."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent/"results"
SCORES = ("mean", "max", "reversal", "jump")


def read(name):
    return json.loads((HERE/f"{name}.json").read_text())


def beats(q, a, b):
    """Scores on which arm a is NOT better than b."""
    return [k for k in SCORES if q[a][k] >= q[b][k]]


if __name__ == "__main__":
    for layout, seed, tag in (("doorway", 10138, "mix"), ("doorway", 80722, "mix"), ("doorway", 10138, "links"),
                              ("doorway", 80722, "links"), ("gallery", 10138, "check"), ("simple", 10138, "check")):
        d = read(f"both_{tag}_{layout}_{seed}_72")
        q, t = d["quality"], d["sustained"]
        print(f"\n### {layout} {seed}, run `{tag}`, {d['patches']:,} patches\n")
        print("| Method | Mean % | Max % | Frame 25 % | Jump % | Frame ms | p95 ms | Not better than cells_1 | Not better than cells_2 |")
        print("|---|---:|---:|---:|---:|---:|---:|---|---|")
        for k, r in q.items():
            print(f"| {k} | {r['mean']:.4f} | {r['max']:.4f} | {r['reversal']:.4f} | {r['jump']:.4f} | {t[k]['median']:.2f} | {t[k]['p95']:.2f} | "
                  +" | ".join(", ".join(beats(q, k, b)) or "-" for b in ("cells_1", "cells_2"))+" |")
    print("\n### Rooms at frames 25 and 49, error against the converged reference and path tracing\n")
    print("| Seed | Frame | Method | Room | Brightness | Error % | PT error % | PT floor % | Mean levels off PT |\n|---|---|---|---|---:|---:|---:|---:|---:|")
    for seed in (10138, 80722):
        q = read(f"both_mix_doorway_{seed}_72")["quality"]
        for frame in ("25", "49"):
            for k in ("cells_1", "cells_2", "linear_0", "linear_n16", "linear_n64r_4g"):
                r = q[k]["rooms"][frame]
                for room in ("front", "rear"):
                    a, p, f = (r[x][room] for x in ("discrete", "path_traced", "discretization"))
                    print(f"| {seed} | {frame} | {k} | {room} | {a['target_Y']:.4f} | {a['relative_rgb_pct']:.3f} | "
                          f"{p['relative_rgb_pct']:.2f} | {f['relative_rgb_pct']:.2f} | {p['mean_levels']:.2f} |")
    print("\n### All timing runs, median frame ms\n")
    runs = {}
    for f in sorted(HERE.glob("*_72.json")):
        d = json.loads(f.read_text())
        if d.get("sustained"):
            runs[f.stem] = {k: v["median"] for k, v in d["sustained"].items()}
    for name, v in runs.items():
        print(name, {k: round(x, 2) for k, x in v.items()})

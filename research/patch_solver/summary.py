"""Tables from the recorded JSON files. Reads results/ only, runs nothing on the GPU.

Errors come from quality_* and bench_* files. They are deterministic, so load on
the machine does not change them. Times come from sustained_* when present and
otherwise from bench_*. Files named contended_* are never used.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent/"results"
SCORES = ("motion_mean_error", "motion_max_error", "jump_error")


def read(name):
    p = HERE/name
    return json.loads(p.read_text()) if p.exists() else None


def bench_times(data):
    out = {}
    for r in data["summary"]:
        t = [f["frame_ms"] for f in data["frames"][r["method"]]]
        out[r["method"]] = dict(median=r["gpu_median_ms"], p95=r["gpu_p95_ms"], samples=r["samples"],
                                fps_from_mean=1000*len(t)/sum(t), full_gathers=r["full_gathers"])
    return out


def match(rows, times, target, keys):
    """Fastest exact-3 arm (with the free bounce) no worse than target on `keys`."""
    good = [m for m in rows if m.startswith("exact3b") and m in times and all(rows[m][k] <= rows[target][k] for k in keys)]
    return min(good, key=lambda m: times[m]["median"]) if good else None


def main():
    for seed, lamp in ((10138, "rear lamp"), (80722, "front lamp")):
        for grid in (72, 144):
            bench = read(f"bench_doorway_{seed}_{grid}_predict_2.json")
            quality = read(f"quality_doorway_{seed}_{grid}.json") or bench
            steady = read(f"sustained_doorway_{seed}_{grid}.json")
            if not bench:
                continue
            rows = {r["method"]: r for r in bench["summary"]+quality["summary"]}
            times = steady["sustained"] if steady else bench_times(bench)
            print(f"\n## Doorway, {lamp}, {grid} grid, {bench['patches']:,} patches. "
                  f"Times: {'sustained blocks' if steady else 'interleaved frames'}\n")
            print("| Method | Full gathers | Mean error | Max error | Jump error | GPU median ms | GPU p95 ms | FPS |")
            print("|---|---:|---:|---:|---:|---:|---:|---:|")
            for m, r in rows.items():
                t = times.get(m)
                tail = f"{t['median']:.2f} | {t['p95']:.2f} | {t['fps_from_mean']:.1f}" if t else "not timed | | "
                print(f"| {m} | {r['full_gathers']} | {r['motion_mean_error']:.3f}% | {r['motion_max_error']:.2f}% | {r['jump_error']:.2f}% | {tail} |")
            print()
            for target in ("netb_3", "netb_4", "cellmean4_1", "cells_1", "cellss_2", "cells_2"):
                if target not in rows or target not in times:
                    continue
                for label, keys in (("all three scores", SCORES), ("mean error only", SCORES[:1])):
                    m = match(rows, times, target, keys)
                    print(f"- {target}, {label}: "+(f"fastest exact-3 that matches is {m}, {times[m]['median']:.2f} vs "
                          f"{times[target]['median']:.2f} ms, {times[m]['median']/times[target]['median']:.2f}x"
                          if m else "no timed exact-3 arm matches"))
            print("\nPath-traced linear error at frames 12, 24, 25, 49 (floor = converged patches):")
            for m in ("exact3b_4", "exact3b_6", "netb_4", "cells_1", "cells_2"):
                if m in rows:
                    print(f"- {m}: "+", ".join(f"{p['pt_linear']:.2f} ({p['floor']['pt_linear']:.2f})" for p in rows[m]["pt"]))
            for m, v in (steady or {}).get("cold", {}).items():
                p = v["parts_ms"]
                print(f"- cold {m}: {v['image_error']:.2f}% in {v['total_ms']['median']:.1f} ms = rays {p['ray_list']:.1f} "
                      f"+ tables {p['tables']:.1f} + solve {p['solve_and_display']:.1f}")


if __name__ == "__main__":
    main()

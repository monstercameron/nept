"""Compare one fixed solver schedule per initialization across all six moving smoke clips."""
import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from statistics import mean

SCENES = {"thick", "thin", "transition", "flash_off", "jet", "sharp"}
FLASH_OFF = 8


def schedules(rows):
    """Reject incomplete grids. Invalid solutions disqualify a schedule, never just the failing clip."""
    by_job = defaultdict(dict)
    for row in rows:
        key = row["method"], row["start"], row["steps"]
        scene = row["scene"]
        if scene in by_job[key]:
            raise ValueError(f"duplicate: {key} {scene}")
        if key[2] <= 0 or not isinstance(key[2], int):
            raise ValueError(f"invalid step count: {key}")
        if len(row["scattered"]) != 15:
            raise ValueError(f"expected 15 moving frames: {key} {scene}")
        if any(not isfinite(row[t]) or row[t] <= 0 for t in ("ms", "p95")):
            raise ValueError(f"invalid timing: {key} {scene}")
        by_job[key][scene] = row
    if not by_job:
        raise ValueError("no measured schedules")
    for key, clips in sorted(by_job.items()):
        if clips.keys() != SCENES:
            raise ValueError(f"unexpected or missing clips: {key} {SCENES ^ clips.keys()}")
        errors = [(v, name, frame) for name, clip in clips.items()
                  for frame, v in enumerate(clip["scattered"], 1)]
        if any(c["invalid"] for c in clips.values()) or any(
                v is None or not isfinite(v) or v < 0 for v, _, _ in errors):
            continue
        worst, scene, frame = max(errors)
        yield dict(method=key[0], start=key[1], steps=key[2], worst=worst, scene=scene, frame=frame,
                   flash=clips["flash_off"]["scattered"][FLASH_OFF-1:],
                   ms=mean(c["ms"] for c in clips.values()), tail=max(c["p95"] for c in clips.values()))


def compare(rows, target):
    """Require every larger tested step count for the same method and start to pass too."""
    jobs = list(schedules(rows))
    by_step = {(j["method"], j["start"], j["steps"]): j for j in jobs}
    counts = defaultdict(set)
    for row in rows:
        counts[row["method"], row["start"]].add(row["steps"])
    for start in sorted({r["start"] for r in rows}):
        ok = []
        for (method, init), steps in counts.items():
            if start != init:
                continue
            for n in sorted(steps, reverse=True):
                job = by_step.get((method, init, n))
                if job is None or job["worst"] >= target:
                    break
                ok.append(job)
        if ok:
            yield start, True, min(ok, key=lambda j: j["ms"])
        else:
            valid = (j for j in jobs if j["start"] == start)
            yield start, False, min(valid, key=lambda j: j["worst"], default=None)


def recovery(errors, target):
    """Count frames from cutoff until every remaining observed error is below target."""
    last_miss = max((i for i, v in enumerate(errors) if v >= target), default=-1)
    return last_miss + 1 if last_miss + 1 < len(errors) else None


def report(data):
    refs = data["references"]
    if len(refs) != len(SCENES) or {r["scene"] for r in refs} != SCENES:
        raise ValueError("incomplete reference set")
    for r in refs:
        for name in ("worst_residual", "worst_torch_residual"):
            if not 0 <= r[name] <= 1e-4:
                raise ValueError(f"unreliable reference: {r['scene']} {name}")
    print(data["device"])
    print("One schedule for all six clips, selected retrospectively from the measured grid.")
    print("Timings are the mean of clip medians and the largest clip p95. Errors use saved precision.")
    for target in (.05, .01):
        print(f"\nWorst relative error in scattered light < {target:.0%}")
        for start, passed, best in compare(data["rows"], target):
            if best is None:
                print(start, "no valid schedule")
                continue
            print("PASS" if passed else "MISS", start, "{method} {steps} steps | {ms:.3f} ms | "
                  "{tail:.3f} ms p95 | {worst:.3%} on {scene} frame {frame}".format(**best))

    print("\nFlash cutoff, 32 red-black sweeps. Recovery counts frames until sustained error below 5%.")
    for job in schedules(data["rows"]):
        if (job["method"], job["steps"]) == ("rb", 32):
            e = job["flash"]
            delay = recovery(e, .05)
            print(job["start"], f"| cutoff {e[0]:.3%} | next {e[1]:.3%} |",
                  "no recovery in clip" if delay is None else f"{delay} frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solve", type=Path)
    report(json.loads(parser.parse_args().solve.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()

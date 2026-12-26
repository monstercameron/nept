"""Score shot-to-shot cache behavior, screen errors and native GPU time."""
import argparse
import json
from pathlib import Path
import numpy as np

from transfer_fit import ROOT, design, field, load, score


def screen(path, count):
    pixels = np.fromfile(path, dtype="u1").reshape(count, 4)[:, :3]
    return pixels.astype("f")


def image_error(a, b):
    # RGB and BGR give identical values for these symmetric statistics.
    return display_metrics(a - b)


def display_metrics(diff):
    delta = np.abs(diff)
    return dict(rmse=float(np.sqrt(np.mean(delta**2, dtype=float))),
                mae=float(np.mean(delta, dtype=float)),
                outliers_pct=float(100*np.mean((delta[:,0] > 12) | (delta[:,1] > 12) | (delta[:,2] > 12))))


def worst_patch(residual, width, height, side=32):
    """Maximum RGB RMS in any contiguous square, in display levels."""
    side = min(side, width, height)
    if side < 1:
        raise ValueError("Empty patch")
    # Sum channels before the integral image. Integer channel errors fit
    # exactly in float32. The prefix sum still needs double precision.
    power = (residual[:, 0]**2 + residual[:, 1]**2 + residual[:, 2]**2).reshape(height, width)
    prefix = np.pad(power.cumsum(1, dtype=float).cumsum(0), ((1, 0), (1, 0)))
    energy = (prefix[side:, side:] - prefix[:-side, side:]
              - prefix[side:, :-side] + prefix[:-side, :-side])
    y, x = np.unravel_index(np.argmax(energy), energy.shape)
    return dict(x=int(x), y=int(y), side=side, rmse=float(np.sqrt(energy[y, x] / 3) / side))


def residual_change(before, after):
    # Compare consecutive signed errors. A real brightness change present
    # in both images cancels. Static bias is reported separately by RMSE.
    return float(np.sqrt(np.mean(np.square(after-before, dtype=float))))


def timings(folder, cfg):
    frames = json.loads((folder / "frames.json").read_text())
    if len(frames) != cfg["frames"]:
        raise ValueError("Incomplete GPU timings")
    measured = frames[cfg["steps"]:]
    result = {}
    for key, rows in (("all", measured), ("switch", [f for f in measured if f["switched"]]),
                      ("steady", [f for f in measured if not f["switched"]])):
        data = np.array([[f["total"], f["gather"] + f["exchange"] + f["estimate"]] for f in rows])
        if not np.isfinite(data).all() or np.any(data <= 0):
            raise ValueError("Invalid GPU result")
        result[key] = dict(count=len(rows), median_ms=float(np.median(data[:, 0])),
                           p95_ms=float(np.percentile(data[:, 0], 95)),
                           surface_median_ms=float(np.median(data[:, 1])))
    # Preserve the matched mask and cycle for each sequential block.
    result["blocks_ms"] = [float(np.median([r["total"] for r in measured[i:i+cfg["steps"]]]))
                           for i in range(0, len(measured), cfg["steps"])]
    return result


def evaluate(folder):
    cfg = json.loads((folder / "settings.json").read_text())
    dataset = folder.parent
    meta, weights = load(dataset)
    n = meta["fit"]["vertices"]
    if cfg["masks"] != meta["holdout"]["masks"]:
        raise ValueError("Mask sequence changed")
    report = dict(config=cfg, variants={})
    for method in cfg["targets"]:
        base = folder / method
        timing = timings(base, cfg)
        table = None
        if method in ("affine","pairs"):
            table = np.fromfile(dataset / (method + ".bin"), dtype="<f2").reshape(n, 24, 4)
            terms = 19 if method == "pairs" else 13
            table = table[:, :terms, :3].transpose(1, 0, 2).astype("f").reshape(terms, -1)
        measurements, parity = {}, 0.
        patches, changes = [], {}
        for mask in cfg["masks"]:
            truth = .5 * (field(dataset / "holdout", mask, n) + field(dataset / "repeat", mask, n))
            measurements[mask] = {}
            if table is not None:
                x = design([mask], method == "pairs")[0].astype("f")
                expected = np.maximum(0, (x @ table).reshape(n, 3))
            prior = None
            changes[mask] = {}
            count = cfg["width"] * cfg["height"]
            for step in cfg["screenSteps"]:
                stem = f"{mask}-{step}"
                a = screen(base / (stem + ".rgba"), count)
                b = screen(folder / "reference" / (stem + ".rgba"), count)
                diff = a-b
                if prior is not None and prior[0] == step-1:
                    changes[mask][step] = residual_change(prior[1], diff)
                prior = step, diff
                if step not in cfg["snapshots"]:
                    continue
                patches.append(dict(mask=mask, step=step, **worst_patch(diff, cfg["width"], cfg["height"])))
                measurements[mask][step] = display_metrics(diff)
            for step in cfg["snapshots"]:
                stem = f"{mask}-{step}"
                value = field(base, stem, n)
                if table is not None:
                    active = weights[0] > 0
                    delta = float(np.abs(value[active] - expected[active]).max())
                    parity = max(delta, parity)
                    if not np.allclose(value[active], expected[active], rtol=1e-5, atol=2e-6):
                        raise ValueError(f"GPU mismatch {method}, {stem}, {delta}")
                measurements[mask][step].update(score(value, truth, weights))
        mean = {}
        for step in cfg["snapshots"]:
            rows = [states[step] for states in measurements.values()]
            mean[step] = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
            mean[step]["worst_rmse"] = max(row["rmse"] for row in rows)
            print(method, step, {k: round(v, 4) for k, v in mean[step].items()})
        worst = max(patches, key=lambda p: p["rmse"])
        change_mean = {step: float(np.mean([x[step] for x in changes.values()]))
                       for step in changes[cfg["masks"][0]]}
        print(method, "worst patch", worst, "adjacent frames", change_mean)
        report["variants"][method] = dict(timing=timing, mean=mean, per_mask=measurements,
                                           gpu_max_abs=parity if table is not None else None,
                                           worst_patch=worst, patches=patches,
                                           temporal=changes, mean_temporal=change_mean)
        print(method, "ms", timing["all"])
    (folder / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    parser.add_argument("bench")
    args = parser.parse_args()
    evaluate(ROOT / args.tag / args.bench)

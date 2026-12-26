"""Check numerical equivalence before accepting a faster frozen capture."""
import argparse
import json
import numpy as np
from transfer_fit import ROOT


def compare(left, right):
    meta = [json.loads((p / "meta.json").read_text()) for p in (left, right)]
    a, b = meta
    for key in ("split", "salt", "steps", "poseHash", "meshHash", "vertices", "groups", "masks"):
        if a[key] != b[key]:
            raise ValueError(f"Capture mismatch in {key}")
    if a.get("frozen", False) or not b.get("frozen", False):
        raise ValueError("Expected ordinary capture followed by fixture reuse")
    report = dict(masks=len(a["masks"]), vertices=a["vertices"], steps=a["steps"],
                  baseline_seconds=a["seconds"], reuse_seconds=b["seconds"])
    for ext in (["f32"] if a["split"] == "fit" else ["f32", "camera"]):
        worst, peak = 0., 0.
        for mask in a["masks"]:
            x, y = [np.fromfile(p / f"{mask}.{ext}", dtype="<f4").reshape(a["vertices"], 4)
                    for p in (left, right)]
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError("Non-finite lighting capture")
            delta = np.abs(x - y)
            worst = max(worst, float(delta.max()))
            peak = max(peak, float(np.sqrt(np.mean(delta**2, dtype=np.float64))))
            if not np.allclose(x, y, rtol=2e-5, atol=3e-6):
                raise ValueError(f"Lighting changed for {mask}.{ext}, max deviation {delta.max()}")
        report[ext] = dict(max_abs=worst, max_rmse=peak)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline")
    parser.add_argument("reuse")
    parser.add_argument("split", choices=("fit", "holdout", "repeat"))
    args = parser.parse_args()
    left, right = [ROOT / run / args.split for run in (args.baseline, args.reuse)]
    out = compare(left, right)
    print(out)
    (right / "parity.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")

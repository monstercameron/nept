"""Can the response to groups of Range 20 lights be added without re-solving?"""
import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2] / ".research/range-quality"
FULL_MASK = (1 << 12) - 1


def read(directory):
    directory = Path(directory)
    meta = json.loads((directory / "transport.json").read_text())
    if meta["mode"] != "dense" or meta["saved"][-1] <= meta["burnIn"]:
        raise ValueError("Expected a stationary dense solve past burn-in")
    groups = np.fromfile(directory / "group.u32", dtype="<u4")
    area = np.fromfile(directory / "area.f32", dtype="<f4").astype(float)
    light = np.fromfile(directory / f"{meta['saved'][-1]}.f32", dtype="<f4").reshape(-1, 4)
    rgb = light[:, :3].astype(float)
    if not len(groups) == len(area) == len(rgb) == meta["vertices"]:
        raise ValueError("Wrong field size")
    if not np.isfinite(rgb).all() or not np.isfinite(area).all() or (area < 0).any():
        raise ValueError("Invalid lighting sample or area")
    return meta, groups, area, rgb


def weighted_error(expected, computed, weights):
    delta = computed - expected
    weights = weights / weights.sum()
    power = weights @ np.sum(expected**2, axis=1)
    error = weights @ np.sum(delta**2, axis=1)
    levels = np.abs(delta).max(axis=1)
    order = np.argsort(levels)
    p95 = levels[order[np.searchsorted(np.cumsum(weights[order]), .95)]]
    return dict(relative_rgb_pct=float(100 * np.sqrt(error / power)) if power else None,
                rgb_rmse=float(np.sqrt(error / 3)),
                luma_bias=float(weights @ (delta @ [.2126, .7152, .0722])),
                p95_max_channel=float(p95),
                negative_area_pct=float(100 * weights @ (computed < 0).any(1)))


def compare(captures):
    if len(captures) != 4:
        raise ValueError("Expected exactly four lighting states")
    first, groups, area, _ = captures[0]
    for meta, ids, weights, _ in captures[1:]:
        for name in ("scene", "path", "poseHash", "meshHash", "salt", "reference",
                     "raysPerStep", "burnIn", "saved", "kinds", "field", "primary"):
            if meta[name] != first[name]:
                raise ValueError(f"Different {name} in {meta['tag']}")
        if not np.array_equal(ids, groups) or not np.array_equal(area, weights):
            raise ValueError("Inconsistent sampling geometry")
    fields = {meta["off"]: rgb for meta, _, _, rgb in captures}
    if len(fields) != 4 or 0 not in fields or FULL_MASK not in fields:
        raise ValueError("Supply all-on, all-off and two different partial states")
    a, b = sorted(fields.keys() - {0, FULL_MASK})
    if a < 0 or b > FULL_MASK or a ^ b != FULL_MASK:
        raise ValueError("The partial states must partition all 12 circuits")
    full, lamps = fields[0], fields[FULL_MASK]
    # Common random numbers cancel noise in a truly linear transport process.
    # Preserve negative values here to expose invalid reconstructed radiance.
    reconstructed = fields[a] + fields[b] - lamps
    valid = (groups > 0) & (groups < len(first["kinds"])) & (area > 0)
    if not valid.any():
        raise ValueError("No valid world surfaces")
    masks = {"world": valid, "shell": valid & (groups == 1), "props": valid & (groups > 1)}
    result = {}
    for label, mask in masks.items():
        if not mask.any():
            continue
        w = area[mask]
        result[label] = dict(
            area_m2=float(w.sum()),
            combined=weighted_error(full[mask], reconstructed[mask], w),
            partial=weighted_error(fields[a][mask], (full - fields[b] + lamps)[mask], w),
        )
    return dict(tags=[m["tag"] for m, *_ in captures], masks=[a, b], results=result,
                configuration={k: first[k] for k in ("scene", "path", "field", "primary", "salt",
                                                     "poseHash", "meshHash", "raysPerStep", "burnIn")},
                steps=first["saved"][-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs=4)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = compare([read(args.root / tag) for tag in args.tags])
    data = json.dumps(report, indent=2, allow_nan=False)
    print(data)
    if args.out:
        args.out.write_text(data + "\n", encoding="utf-8")

"""How much does ceiling bounce change at the same point when props are absent?"""
import argparse
import json
from pathlib import Path

import numpy as np


def ceiling(path):
    """Keep the two independent final gathers separate. Omit practical lamps."""
    raw = np.fromfile(path, dtype="<f4").reshape(-1, 84)
    if not len(raw) or not np.isfinite(raw).all():
        raise ValueError(f"Missing or nonfinite data in {path}")
    lamps = raw[:, 6:].reshape(-1, 2, 13, 3)
    return raw[:, :6], lamps[:, :, :12].sum(axis=2, dtype=np.float64)


def contrast(a, b):
    """Compare equal-count half-gathers from two frozen fields, in linear RGB.

    The two worlds may share query rays. The *halves* must use independent
    draws. This cannot remove error shared through either upstream solve.
    """
    if a.shape != b.shape or a.shape[1:] != (2, 3) or not len(a):
        raise ValueError("Expected matched pairs of RGB half-gathers")
    d = a - b
    # The sign matters. A nonpositive estimate cannot resolve a difference.
    power = float(np.mean(d[:, 0] * d[:, 1]))
    residual = float(np.mean(((d[:, 0] - d[:, 1]) / 2) ** 2))
    pooled = float(np.mean((a.mean(axis=1)**2 + b.mean(axis=1)**2) / 2))
    return {
        "vertices": len(a),
        "pooled_rms": pooled**0.5,
        "observed_delta_rms": float(np.sqrt(np.mean(d.mean(axis=1)**2))),
        "gather_noise_rms": residual**0.5,
        "delta_power": power,
        "midpoint_rms_over_pooled": 0.5 * (power / pooled)**0.5 if power > 0 and pooled else None,
    }


def analyze(folder):
    # Keep fabric fixed across the prop comparison, then isolate fabric.
    fields = {}
    coords = None
    for name in ("full-nearest", "room-nearest-cloth", "room-nearest"):
        points, fields[name] = ceiling(folder / (name + ".bin"))
        if coords is not None and not np.array_equal(coords, points):
            raise ValueError(f"Receiver positions or normals differ in {name}")
        coords = points
    owners = np.fromfile(folder / "owner.i32", dtype="<i4").reshape(-1, 3)
    if len(owners) != len(coords) or len(np.unique(owners[:, 0])) != len(coords):
        raise ValueError("Receiver IDs must match the field count and be unique")
    result = {}
    for intervention, left, right in (
        ("remove_props", "full-nearest", "room-nearest-cloth"),
        ("remove_fabric_from_empty_room", "room-nearest-cloth", "room-nearest"),
    ):
        a, b = fields[left], fields[right]
        by_kind = {}
        for kind in np.unique(owners[:, 2]):
            mask = owners[:, 2] == kind
            by_kind[str(kind)] = contrast(a[mask], b[mask])
        result[intervention] = {"all": contrast(a, b), "by_kind": by_kind}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed mover_bounce parity directory")
    print(json.dumps(analyze(parser.parse_args().folder), indent=2, allow_nan=False))

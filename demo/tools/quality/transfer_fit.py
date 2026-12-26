"""Predict the bounced field as a function of which ceiling circuits are live."""
import argparse
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / ".research/range-quality"


def features(masks, pairs):
    """Twelve bit indicators. Optionally add six per-row XOR interactions."""
    masks = np.asarray(masks, dtype=np.int32)
    if masks.ndim != 1 or np.any((masks < 0) | (masks > 4095)):
        raise ValueError("Expected a list of 12-bit outage masks")
    on = 1 - ((masks[:, None] >> np.arange(12)) & 1)
    if not pairs:
        return on.astype(float)
    return np.column_stack((on, on[:, ::2] ^ on[:, 1::2])).astype(float)


def mapping(masks, pairs):
    """Least squares subject to two equality constraints, one at each endpoint.

    Remove the straight line joining black-out and all-on fields. Fit only
    differences orthogonal to the all-ones vector in the linear part. The
    six pair terms are already zero at both endpoints. Fold the straight
    line and intercept back into the coefficients for direct GPU evaluation.
    """
    x = features(masks, pairs)
    if len(set(masks)) != len(masks) or not {0, 4095} <= set(masks):
        raise ValueError("Expected distinct masks including both endpoints")
    identity = np.eye(len(masks))
    off, full = identity[masks.index(4095)], identity[masks.index(0)]
    fixed = (full - off) / 12
    fraction = x[:, :12].mean(axis=1, keepdims=True)
    residual = identity - off - fraction * (full - off)
    x[:, :12] -= fraction
    if np.linalg.matrix_rank(x) != x.shape[1] - 1:
        raise ValueError("Training states do not span the proposed features")
    coeff = np.linalg.pinv(x, rcond=1e-10) @ residual
    coeff[:12] += fixed
    return np.vstack((off, coeff))


def design(masks, pairs):
    return np.column_stack((np.ones(len(masks)), features(masks, pairs)))


def field(folder, mask, count):
    data = np.fromfile(folder / f"{mask}.f32", dtype="<f4").reshape(count, 4)[:, :3]
    if not np.isfinite(data).all() or np.min(data) < 0:
        raise ValueError("Invalid nonnegative light field")
    return data


def load(root):
    meta = {k: json.loads((root / k / "meta.json").read_text()) for k in ("fit", "holdout", "repeat")}
    if len({d["salt"] for d in meta.values()}) != 3:
        raise ValueError("Expected different integration seeds")
    for key in ("vertices", "meshHash", "poseHash", "groups"):
        if len({d[key] for d in meta.values()}) != 1:
            raise ValueError(f"Geometry mismatch in {key}")
    a, b = meta["holdout"], meta["repeat"]
    if a["masks"] != b["masks"] or a["steps"] != b["steps"]:
        raise ValueError("Expected matched independent references")
    if set(a["masks"]) & set(meta["fit"]["masks"]):
        raise ValueError("Test leakage")
    n = a["vertices"]
    ids = np.fromfile(root / "fit/groups.u32", dtype="<u4").reshape(n)
    area = np.fromfile(root / "fit/areas.f32", dtype="<f4").reshape(n).astype(float)
    active = (ids > 0) & (ids < a["groups"]) & (area > 0)
    weights = np.stack([area * active, area * (ids == 1), area * active * (ids > 1)])
    if not np.isfinite(weights).all() or np.any(weights.sum(1) <= 0):
        raise ValueError("Invalid surface areas")
    return meta, weights


def score(observed, reference, weights):
    def power(a):
        return weights @ np.sum(np.square(a, dtype=float), axis=1)
    ratio = 100 * np.sqrt(power(observed - reference) / power(reference))
    return dict(zip(("world", "shell", "props"), ratio.tolist()))


def pack(coeff):
    n = coeff.shape[1]
    # Two vec2<u32> coefficients per vec4<u32>. 12 slots per vertex.
    packed = np.zeros((n, 24, 4), dtype="<f2")
    packed[:, :len(coeff), :3] = coeff.transpose(1, 0, 2)
    if not np.isfinite(packed).all():
        raise ValueError("Unrepresentable coefficients")
    return packed


def main(root):
    meta, weights = load(root)
    masks = meta["fit"]["masks"]
    n = meta["fit"]["vertices"]
    y = np.stack([field(root / "fit", m, n) for m in masks]).reshape(len(masks), -1)
    results = {"captures": meta, "scores": {}}
    tests = meta["holdout"]["masks"]
    # A direct superposition control built from the same training captures.
    # These 12 masks each leave a single ceiling strip on.
    lamps = y[masks.index(4095)]
    single = np.stack([y[masks.index(4095 ^ (1 << i))] - lamps for i in range(12)])
    for k in tests:
        a = field(root / "holdout", k, n)
        b = field(root / "repeat", k, n)
        guess = lamps + features([k], False)[0].astype("f") @ single
        results["scores"][k] = {"independent": score(a, b, weights),
                               "single": score(np.maximum(0, guess.reshape(n, 3)), .5 * (a+b), weights)}
    for pairs in (False, True):
        start = time.perf_counter()
        transform = mapping(masks, pairs)
        coeff = (transform.astype("f") @ y).reshape(len(transform), n, 3)
        packed = pack(coeff)
        name = "pairs" if pairs else "affine"
        packed.tofile(root / (name + ".bin"))
        results[name] = dict(terms=len(transform), bytes=packed.nbytes,
                             fit_and_write_seconds=time.perf_counter() - start)
        # Include quantization and the nonnegative output clamp used by WGSL.
        coeff = packed[:, :len(transform), :3].transpose(1, 0, 2).astype("f").reshape(len(transform), -1)
        for mask, x in zip(tests, design(tests, pairs)):
            prediction = np.maximum(0, (x.astype("f") @ coeff).reshape(n, 3))
            a = field(root / "holdout", mask, n)
            b = field(root / "repeat", mask, n)
            results["scores"][mask][name] = score(prediction, (a + b) * .5, weights)
    for key in ("independent", "single", "affine", "pairs"):
        for region in ("world", "props"):
            values = [v[key][region] for v in results["scores"].values()]
            print(key, region, "mean %, worst %", round(float(np.mean(values)), 4), round(max(values), 4))
    (root / "fit.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag")
    main(ROOT / parser.parse_args().tag)

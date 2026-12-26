"""Measure how long the old lighting survives in recorded crate jumps.

Input is one completed aftermath.mjs file pair. This analysis reads only
the recorded RGB values and does not require a WebGPU device.
"""
from argparse import ArgumentParser
from array import array
import json
from math import isfinite, sqrt
from pathlib import Path
from statistics import mean
import sys


def analyze(meta, values):
    names = meta["arrays"]
    count = len(meta["rows"])
    if not meta.get("jump") or meta["moving"] or meta["total"]:
        raise ValueError("Expected a single crate jump with isolated ceiling bounce")
    if len(names) != len(set(names)) or len(values) != len(names)*count*6:
        raise ValueError("Duplicate arrays or inconsistent sample count")
    if not all(isfinite(x) for x in values):
        raise ValueError("Nonfinite capture")
    if not len(meta["seen"]) == len(meta["tags"]) == count:
        raise ValueError("Invalid visibility mask")
    offsets = {name: i*count*6 for i, name in enumerate(names)}
    out = {}
    for tag, label in enumerate(("crate", "old", "new", "far")):
        channels = [6*i+c for i, t in enumerate(meta["tags"])
                    if tag == t and meta["seen"][i] for c in range(3)]
        if not channels:
            continue

        def reference(name):
            k = offsets[name]
            return [(values[k+c] + values[k+c+3])/2 for c in channels]

        truth = reference("ref-12")  # All scored frames share the final pose.
        power = sum(x*x for x in truth)
        light = sum(x*x for x in reference("light"))
        if not power or not light:
            raise ValueError(f"Dark reference in {label}")
        row = {"visible": len(channels)//3, "bounce_fraction": sqrt(power/light)}
        for arm in ("live", "resident", "refresh-4", "refresh-24"):
            trials = []
            for phase in range(len(meta["phases"])):
                def read(frame):
                    k = offsets[f"{arm}/{phase}/{frame}"]
                    return [values[k+c] for c in channels]

                frames = [read(f) for f in (1, 2, 3, 4, 12, 240)]
                losses = [sum((x-y)**2 for x, y in zip(rgb, truth)) for rgb in frames]
                stable = [j for j in range(0, len(channels), 3)
                          if all(rgb[j:j+3] == frames[0][j:j+3] for rgb in frames[1:4])]
                steady_loss = sum((frames[0][j+c]-truth[j+c])**2 for j in stable for c in range(3))
                early = mean(losses[:4])
                trials.append(dict(early_rms=sqrt(early/power), scaled_rms=sqrt(early/light),
                                   same_fraction=len(stable)/row["visible"],
                                   same_loss_fraction=steady_loss/early if early else 0,
                                   frame12=sqrt(losses[4]/power), frame240=sqrt(losses[5]/power)))
            row[arm] = {key: mean(t[key] for t in trials) for key in trials[0]}
        out[label] = row
    return dict(event=meta["name"], replicates=len(meta["phases"]), regions=out)


def load(path):
    values = array("f")
    values.frombytes(path.with_suffix(".f32").read_bytes())
    if sys.byteorder == "big":
        values.byteswap()
    return analyze(json.loads(path.read_text()), values)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    print(json.dumps(load(parser.parse_args().capture), indent=2, allow_nan=False))

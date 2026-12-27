"""Timing of one host run: python host/times.py <warmup> <frames> [runs]"""
import os, subprocess, sys
import numpy as np

HOST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "host")


def run(warmup, frames, mode="bench"):
    out = subprocess.run([os.path.join(HOST, "range.exe"), mode, str(warmup), str(frames)], cwd=HOST, capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(out.stdout)
    t = np.fromfile(os.path.join(HOST, "range.times"), np.dtype([("start", "<u8"), ("gpu", "<f4"), ("submit", "<u4")]))[warmup:]
    return np.diff(t["start"].astype(np.int64)) / 1e4, t["gpu"][:-2], t["submit"] / 1e4


if __name__ == "__main__":
    warmup, frames, runs = (list(map(int, sys.argv[1:])) + [60, 3540, 1][len(sys.argv) - 1:])[:3]
    for _ in range(runs):
        wall, gpu, submit = run(warmup, frames)
        row = lambda n, v: print(f"  {n:8s} mean {v.mean():6.3f}  median {np.median(v):6.3f}  p95 {np.percentile(v, 95):6.3f}  max {v.max():7.3f} ms")
        print(f"{len(wall) + 1} frames, {1000 / wall.mean():.1f} FPS")
        row("frame", wall), row("GPU", gpu), row("submit", submit)

"""Compare the host's own frames with WebGPU: python host/compare.py [frames]

Runs `range.exe dump`, a continuous run from frame 0, and reads the images it
saved at the captured frames.
"""
import os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAP, HOST = os.path.join(ROOT, "build", "cap", "state"), os.path.join(ROOT, "build", "host")
W, H = 1920, 1080


def score(a, b):
    e = np.abs(a[..., :3].astype(int) - b[..., :3])
    return 10 * np.log10(255 ** 2 / (e.astype(float) ** 2).mean()), 100 * np.mean(e.max(-1) == 0), int((e.max(-1) > 8).sum())


if __name__ == "__main__":
    last = int(sys.argv[1]) if len(sys.argv) > 1 else 3073
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([os.path.join(HOST, "range.exe"), "dump", str(last)], cwd=d, capture_output=True, text=True)
        print(r.stdout.strip())
        with open(os.path.join(d, "range.frames"), "rb") as images:
            for f in sorted(map(int, os.listdir(CAP))):
                path = os.path.join(CAP, str(f), "t0.bin")
                if f < last and os.path.exists(path):
                    got = np.frombuffer(images.read(W * H * 4), np.uint8).reshape(H, W, 4)
                    p, same, over = score(np.fromfile(path, np.uint8).reshape(H, W, 4), got)
                    print(f"{f:5d}  {p:6.2f} dB  identical {same:5.1f}%  over 8: {over} px")

"""GPU time of every kernel on captured frames: python tools/profile_kernels.py [frames...]"""
import sys, json, os
sys.path.insert(0, os.path.dirname(__file__))
from verify import *

REF = dict(gather=1.852, trace=1.125, composite=.873, finish=.434, learnedTemporal=.408, shutterPresent=.344, reconstruct=.326,
           bloom=.316, spreadReturns=.256, beamDepth=.174, seedReturns=.160, estimate=.120, exchange=.104, impulseDepth=.052)
if __name__ == "__main__":
    r = Renderer()
    acc = {}
    frames = list(map(int, sys.argv[1:])) or [6, 222, 280, 714, 1501, 3072]
    for f in frames:
        r.load_state(f - 1)
        rec = []
        launch = r.cu.launch
        r.cu.launch = lambda fn, grid, block, p: (rec.append((fn, grid, block, p)), launch(fn, grid, block, p))
        r.frame(f)
        r.cu.launch = launch
        name = {v.value if hasattr(v, "value") else v: k for k, v in r.fn.items()}
        tot = {}
        for fn, grid, block, p in rec:
            launch(fn, grid, block, p)
            t = r.cu.time(lambda: [launch(fn, grid, block, p) for _ in range(8)]) / 8
            k = name[fn.value if hasattr(fn, "value") else fn]
            tot[k] = tot.get(k, 0) + t
        for k, v in tot.items():
            acc.setdefault(k, {})[f] = v
    print(f"{'kernel':26s}" + "".join(f"{f:>9d}" for f in frames) + "   webgpu mean")
    for k, v in acc.items():
        print(f"{k:26s}" + "".join(f"{v.get(f, 0):9.3f}" for f in frames) + (f"{REF[k]:12.3f}" if k in REF else ""))
    print(f"{'total ms':26s}" + "".join(f"{sum(v.get(f, 0) for v in acc.values()):9.3f}" for f in frames))

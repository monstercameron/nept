"""GPU milliseconds per pass: python tools/profile_rays.py [frames...]"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rays import *

REF = dict(transform=None, primary=None, shade=2.034, gather=1.852, trace=1.125, composite=.873, finish=.434, learnedTemporal=.408,
           shutterPresent=.344, reconstruct=.326, bloom=.316, effectBlend=.272, spreadReturns=.256, beamDepth=.174, seedReturns=.160,
           estimate=.120, exchange=.104, impulseDepth=.052)
CLOTH_REF = .379


def profile(r, frames, repeat=16):
    acc, order = {}, []
    run, shoot, build = r.run, r.shoot, r.rt._build
    tag = [None]

    def timed(name, work):
        work()
        t = r.cu.time(lambda: [work() for _ in range(repeat)]) / repeat
        k = "cloth" if name in CLOTH or name == "publish" else name
        if k not in order:
            order.append(k)
        acc.setdefault(k, {}).setdefault(tag[0], 0)
        acc[k][tag[0]] += t

    names = {id(r.ias): "ias", id(r.gas): "weapon refit", id(r.accels[1000]): "cloth refit"} if r.ias else {}
    r.run = lambda e, g, x=None: timed(e, lambda: run(e, g, x))
    r.shoot = lambda e, *a: timed(e, lambda: shoot(e, *a))
    r.rt._build = lambda a, s=None, e=None: timed(names.get(id(a), "accel"), lambda: build(a, s, e))
    for f in frames:
        tag[0] = f
        r.load_state(f - 1)
        r.frame(f)
    r.run, r.shoot, r.rt._build = run, shoot, build
    print(f"{'pass':18s}" + "".join(f"{f:>8d}" for f in frames) + f"{'mean':>9s}{'webgpu':>9s}")
    total = 0
    for k in order:
        row = [acc[k].get(f, 0) for f in frames]
        total += np.mean(row)
        ref = CLOTH_REF if k == "cloth" else REF.get(k)
        print(f"{k:18s}" + "".join(f"{x:8.3f}" for x in row) + f"{np.mean(row):9.3f}" + (f"{ref:9.3f}" if ref else ""))
    print(f"{'total':18s}" + "".join(f"{sum(acc[k].get(f, 0) for k in order):8.3f}" for f in frames) + f"{total:9.3f}{9.347:9.3f}")
    return acc


if __name__ == "__main__":
    r = RayRenderer()
    r.load_state(5)
    r.frame(6)
    profile(r, list(map(int, sys.argv[1:])) or [6, 222, 280, 714, 1501, 3072])

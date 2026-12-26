"""Native 16:9 Fast-mode timing, including tone mapping and transfer to host."""
import argparse
import json
from statistics import mean, median

import torch
from PIL import Image

from adaptive import FULL_HD, dimensions
from cornell import ROOT, Cornell, clock, network
from motion_model import load, prepare
from moving_objects import N, capture, make_lamp, solve
from selective import PathIndex, compile_index
from shape_runtime import SELECTED, ShapeCamera

OUT = ROOT / "hd_results"


def stats(ms):
    return dict(frames=len(ms), mean_ms=mean(ms), median_ms=median(ms),
                p95_ms=sorted(ms)[int(.95*len(ms))], fps=1000/mean(ms),
                within_budget=sum(t <= 1000/60 for t in ms))


@torch.no_grad()
def run(size, cycles, label, profiles):
    OUT.mkdir(exist_ok=True)
    s = Cornell(8, 1024)
    s.setup()
    model = network()
    idx = PathIndex(s, compile_index(), [0,1,2,3])
    initial = list(solve(s.transport, s.rho, s.e, model, 6))[-1]
    from hd_camera import HDCamera
    for profile in profiles:
        draw = (ShapeCamera(s, SELECTED, size=size) if profile < 0 else
                HDCamera(s, profile=profile, size=size))
        benchmark(s,model,idx,initial,draw,size,cycles,
                  label if profile<0 else f"{label}_{profile}")


def benchmark(s,model,idx,initial,draw,size,cycles,label):
    render, history = capture(s, model, make_lamp(s), 256, "all", initial, idx.update,
                              substeps=2, coefficients=prepare(load(), s.rho), camera=draw, size=size)
    draw.reset()
    w, h = dimensions(size)
    length = 2*N
    for i in range(1, length+1):
        rgb = render(i)
        if i in (50,144):
            assert rgb.shape == (h,w,3)
            assert torch.isfinite(history).all()
            assert all((draw.tags==tag).any() for tag in (1,2,3,4))
            print(w,h,i,"cached",float((draw.budget==0).float().mean()),
                  "rays/pixel",float(draw.budget.float().mean()),flush=True)
            Image.fromarray(rgb).save(OUT/f"{label}_{i}.png")
    ms, loops = [], []
    for loop in range(cycles):
        for i in range(1, length+1):
            start = clock()
            rgb = render(i)
            ms.append(clock()-start)
        loops.append(stats(ms[-length:]))
        print(loops[-1], flush=True)
    data = dict(resolution=[w,h], model=SELECTED, summary=stats(ms), cycles=loops, ms=ms)
    print(data["summary"], flush=True)
    (OUT/f"{label}.json").write_text(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--square", action="store_true")
    parser.add_argument("--label", default="native")
    parser.add_argument("--profiles", nargs="+", type=int, choices=(-1,0,1,2), default=[-1])
    a = parser.parse_args()
    run(768 if a.square else FULL_HD, a.cycles, a.label, a.profiles)

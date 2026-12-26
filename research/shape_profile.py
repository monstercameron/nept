"""CUDA event diagnostics for one instrumented loop. Exclude host copy and window."""
import json
from statistics import mean

import torch

from cornell import Cornell, network
from motion_model import load, prepare
from moving_objects import capture, make_lamp, solve, N
from reconstruct import Reconstruction, SIZE, compile_kernels
from selective import PathIndex, compile_index
from shape_runtime import OUT, SELECTED, ShapeCamera


@torch.no_grad()
def run():
    s = Cornell(8,1024)
    s.setup()
    model = network()
    lamp = make_lamp(s)
    initial = list(solve(s.transport,s.rho,s.e,model,6))[-1]
    idx = PathIndex(s, compile_index(), [0,1,2,3])
    coefficients = prepare(load(), s.rho)
    events = {}
    def instrument(kernels, name):
        func = kernels[name]
        start, end = (torch.cuda.Event(enable_timing=True, external=True) for _ in range(2))
        events[name] = start,end
        def measure(**kwargs):
            start.record()
            func(**kwargs)
            end.record()
        kernels[name] = measure
    instrument(idx.k, "tile_links")
    instrument(s.kernels, "gather_material")
    results = {}
    for key in ("current","fast"):
        draw = (Reconstruction(s,compile_kernels()) if key=="current" else
                ShapeCamera(s,SELECTED))
        for name in ("plan_view","sample_view","resolve_view"):
            instrument(draw.k, name)
        render, history = capture(s,model,lamp,256,"all",initial,idx.update,
                                  coefficients=coefficients,camera=draw,size=SIZE)
        draw.reset()
        ms = {k:[] for k in events}
        for i in range(1,N+1):
            render(i)
            for k,(a,b) in events.items():
                ms[k].append(a.elapsed_time(b))
        results[key] = {k:mean(v) for k,v in ms.items()}
        print(key,results[key],flush=True)
    (OUT/"profile.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    run()

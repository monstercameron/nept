"""Repeat the 128-sample motion test with a forced stationary rebuild control."""
import json
from itertools import permutations
from statistics import mean, median

import torch

from moving_objects import N, OUT, Cornell, capture, clock, make_lamp, network, solve


@torch.no_grad()
def run():
    model=network()
    jobs={}
    for mode in ("static","rebuild","silver","all"):
        s=Cornell(8,1024)
        s.setup()
        initial=list(solve(s.transport,s.rho,s.e,model,6))[-1]
        frame,state=capture(s,model,make_lamp(s),128,mode,initial)
        # Retain the scene and its CUDA tensors for the lifetime of the graph.
        jobs[mode]=(s,frame,state)
    orders=list(permutations(jobs))
    rows={k:[] for k in jobs}
    for i in range(1,3*N+1):
        outputs={}
        for mode in orders[(i-1)%len(orders)]:
            scene,frame,_=jobs[mode]
            start=clock()
            pixels=frame(i)
            elapsed=clock()-start
            rows[mode].append(elapsed)
            outputs[mode]=pixels
        assert (outputs["static"]==outputs["rebuild"]).all()
        if i%N==0:
            print(i,{key:round(mean(values[-N:]),3) for key,values in rows.items()},flush=True)
    info={}
    for key,v in rows.items():
        info[key]=dict(fps=1000/mean(v),mean_ms=mean(v),median_ms=median(v),
                       p95_ms=sorted(v)[int(len(v)*.95)],within_budget=sum(t<=1000/60 for t in v),
                       cycle_fps=[1000/mean(v[i:i+N]) for i in range(0,len(v),N)])
        assert torch.isfinite(jobs[key][2]).all()
    print(info,flush=True)
    (OUT/"128"/"repeat.json").write_text(json.dumps(
        dict(summary=info,frames_ms=rows,control_pixel_match=True),indent=2,allow_nan=False))


if __name__=="__main__":
    run()

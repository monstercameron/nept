"""CUDA Graph replay of the motion test, including history maintenance and display."""
import json
from statistics import mean,median

import torch
from PIL import Image
from temporal import (POSITIONS, CUT, OUT, SEED, LayoutScene, configure, res,
                      emitter, references, solve, predict, error)


def record(f,rho,lamp,view,mode,steps):
    pos=torch.zeros((),device="cuda")
    last=torch.zeros_like(rho)
    older=torch.zeros_like(rho)
    def forward():
        e=lamp(pos)
        guess=predict(last,older,mode)
        for y in solve(f,rho,e,res.model,steps,guess):
            pass
        rgb=(y+e)[0,view]
        if mode=="predict":
            older.copy_(last)
        last.copy_(y)
        return ((rgb/(1+rgb))**(1/2.2)*255).round().byte()
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output=forward()
    def frame(offset):
        pos.fill_(offset)
        graph.replay()
        return output.cpu().numpy()
    return frame,last,older


@torch.no_grad()
def benchmark(layout,factor,cycles=3):
    out=OUT/f"{layout}_{9*factor}_graph"
    out.mkdir(exist_ok=True,parents=True)
    scene=LayoutScene(SEED,layout)
    lamp=emitter(scene,factor)
    start=res.clock()
    f,rho,_,e,view,missed,hits=scene.prepare(factor)
    setup=res.clock()-start
    torch.testing.assert_close(lamp(0),e)
    mask=scene.faces[scene.base]!=3
    ref=references(f,rho,view,mask,lamp,res.model,factor)
    cold=4 if layout=="simple" else 9
    method,steps=("reuse",1) if layout=="simple" else ("predict",2)
    jobs={"cold":record(f,rho,lamp,view,"cold",cold),
          "temporal":record(f,rho,lamp,view,method,steps)}
    positions=[0]+POSITIONS[1:CUT]*cycles+POSITIONS[CUT:]
    cut=1+48*cycles
    rows={k:[] for k in jobs}
    for i,pos in enumerate(positions):
        for key in (["cold","temporal"] if i%2 else ["temporal","cold"]):
            frame,last,older=jobs[key]
            reset=i in (0,cut)
            start=res.clock()
            if reset and key=="temporal":
                im=jobs["cold"][0](pos)
                last.copy_(jobs["cold"][1])
                older.copy_(last)
            else:
                im=frame(pos)
            ms=res.clock()-start
            err=error(last,ref(pos),view,mask)
            if not torch.isfinite(last).all():
                raise ValueError("Nonfinite lighting")
            if i in (0,12,24,25,cut):
                Image.fromarray(im).save(out/f"{key}_{i}.png")
            if i==0:
                check=list(solve(f,rho,e,res.model,cold))[-1]
                torch.testing.assert_close(check,last,atol=1e-5,rtol=1e-5)
            rows[key].append(dict(frame=i,position=pos,ms=ms,error=err))
    result={}
    for key,v in rows.items():
        times=[r["ms"] for r in v[1:cut]]
        errs=[r["error"] for r in v[1:cut]]
        result[key]=dict(mean_ms=mean(times),median_ms=median(times),
            fps=1000/mean(times),p95_ms=sorted(times)[int(len(times)*.95)],
            under_budget=sum(t<=1000/60 for t in times),mean_error=mean(errs),
            max_error=max(errs),over_1pct=sum(e>1 for e in errs),
            cut_ms=v[cut]["ms"],all_fps=1000/mean(r["ms"] for r in v))
    print(layout,factor,result,flush=True)
    (out/"run.json").write_text(json.dumps(dict(layout=layout,n=9*factor,method=method,
        steps=steps,setup_ms=setup,cut=cut,summary=result,frames=rows),indent=2,allow_nan=False))


if __name__=="__main__":
    res.initialize()
    for layout in ["simple","doorway"]:
        configure(layout)
        for factor in [4,8]:
            benchmark(layout,factor)

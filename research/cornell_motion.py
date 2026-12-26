"""CUDA Graph timing with a moving area light and static mixed-material geometry."""
import argparse
import json
from statistics import mean

from PIL import Image
import torch

from cornell import Cornell, ROOT, clock, display_rgb, network
from temporal import solve


def record(s,model,lamp,steps,reuse,spp):
    pos=torch.zeros((),device="cuda")
    x=torch.zeros_like(s.e)
    def forward():
        s.scene[2,2].copy_(2/9+pos/144)
        e=lamp(pos)
        for y in solve(s.transport,s.rho,e,model,steps,x if reuse else None):
            pass
        x.copy_(y)
        return display_rgb(s.render(384,spp,y/s.rho))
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
    return frame,x


@torch.no_grad()
def run(spp):
    out=ROOT/"cornell"/("motion" if spp==32 else f"motion_{spp}")
    out.mkdir(parents=True,exist_ok=True)
    model=network()
    s=Cornell(8,1024)
    t=clock()
    s.setup()
    setup_ms=clock()-t
    # Ceiling patches use z as the first tangent coordinate. Move the light
    # a half fine-grid patch per frame and keep fractional edge coverage.
    z=(s.geom.pos[:,2]*9).floor().repeat_interleave(64)*8
    z+=(torch.arange(s.p,device="cuda")//8)%8
    ceiling=(s.geom.face==3).repeat_interleave(64)
    x=s.geom.pos[:,0].repeat_interleave(64)
    color=(ceiling & (x>3/9) & (x<6/9))[:,None]*s.scene[4]
    def lamp(offset):
        a=16+offset*.5
        return (color*((z+1-a).clamp(0,1)-(z+1-a-32).clamp(0,1))[:,None])[None]
    torch.testing.assert_close(lamp(0),s.e)
    refs={}
    for pos in range(0,13,2):
        e=lamp(pos)
        for y in solve(s.transport,s.rho,e,model,24):
            pass
        assert (s.rho*s.transport(y+e)-y).abs().max()<2e-6
        refs[pos]=y
    cold=record(s,model,lamp,6,False,spp)
    reuse=record(s,model,lamp,1,True,spp)
    im=cold[0](0)
    baseline=display_rgb(s.render(384,spp,s.solve(model,6))).cpu().numpy()
    assert im.tobytes()==baseline.tobytes()
    Image.fromarray(im).save(out/"initial.png")
    reuse[1].copy_(cold[1])
    clock()
    results=dict(fresh=[],reuse=[])
    for i in range(1,145):
        j=i%48
        pos=min(j,48-j)*.5
        base=int(pos//2)*2
        target=torch.lerp(refs[base],refs[min(base+2,12)],(pos-base)/2)
        order=[("fresh",cold),("reuse",reuse)]
        for key,(frame,light) in (order if i%2 else reversed(order)):
            start=clock()
            pixels=frame(pos)
            elapsed=clock()-start
            err=100*((light-target).norm()/target.norm()).item()
            assert torch.isfinite(light).all()
            results[key].append(dict(frame=i,position=pos,ms=elapsed,patch_error_pct=err))
            if i in [1,24,25,48]:
                Image.fromarray(pixels).save(out/f"{key}_{i}.png")
    summary={}
    for key,rows in results.items():
        times=[r["ms"] for r in rows]
        errors=[r["patch_error_pct"] for r in rows]
        summary[key]=dict(fps=1000/mean(times),mean_ms=mean(times),
            p95_ms=sorted(times)[136],within_budget=sum(t<=1000/60 for t in times),
            mean_error=mean(errors),max_error=max(errors))
    print(summary)
    (out/"run.json").write_text(json.dumps(dict(spp=spp,setup_ms=setup_ms,summary=summary,
        frames=results),indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--spp",type=int,default=32,choices=(32,128,256))
    run(parser.parse_args().spp)

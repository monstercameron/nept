"""Compare CUDA Graphs with and without spatial invalidation on matched motion."""
import argparse
import json
from statistics import mean,median

import torch

from cornell import Cornell, ROOT, clock, network
from moving_objects import capture, make_lamp, solve, pose, N
from selective import PathIndex, compile_index


def stats(ms):
    return dict(mean_ms=mean(ms),median_ms=median(ms),fps=1000/mean(ms),
                within_budget=sum(x<=1000/60 for x in ms),
                p95_ms=sorted(ms)[int(.95*len(ms))],
                cycle_fps=[1000/mean(ms[i:i+N]) for i in range(0,len(ms),N)])


def initial(s,model):
    return list(solve(s.transport,s.rho,s.e,model,6))[-1]


def same_links(a,b,i):
    assert torch.equal(a.hits,b.hits),f"Hit mismatch at {i}"
    assert torch.equal(a.weights,b.weights),f"Weight mismatch at {i}"


@torch.no_grad()
def benchmark(mode,kernels,model,args):
    out=ROOT/"selective_results"/args.label
    out.mkdir(exist_ok=True,parents=True)
    moving=[2] if mode=="silver" else [0,1,2,3]
    full,part=Cornell(8,1024),Cornell(8,1024)
    full.setup()
    part.setup()
    t=clock()
    index=PathIndex(part,kernels,moving,tiled=not args.queue)
    cost=clock()-t
    print(mode,"index ms",round(cost,3),flush=True)
    assert torch.equal(part.hits,full.hits)
    base=capture(full,model,make_lamp(full),args.spp,mode,initial(full,model))
    test=capture(part,model,make_lamp(part),args.spp,mode,initial(part,model),index.update)
    candidates=[]
    changed=[]
    # Separate full verification pass to keep comparisons out of the benchmark.
    if not args.timing_only:
        at=make_lamp(full)
        for i in range(1,N+1):
            previous=base[1].clone() if i%24==1 else None
            a=base[0](i)
            changed.append(((part.hits!=full.hits) |
                            (part.weights.view(torch.int32).squeeze(-1)!=
                             full.weights.view(torch.int32).squeeze(-1))).sum().item())
            b=test[0](i)
            candidates.append(index.size.item())
            same_links(full,part,i)
            assert torch.equal(base[1],test[1]),f"Radiance mismatch at {i}"
            assert (a==b).all(),f"Frame mismatch at {i}"
            if previous is not None:
                from moving_objects import lamp_position
                eager=next(solve(full.transport,full.rho,at(lamp_position(i)),model,1,previous))
                torch.testing.assert_close(base[1],eager,rtol=0,atol=0)
        print(mode,"verified",N,"frames, candidates",mean(candidates)/full.hits.numel(),
              "changed",mean(changed)/full.hits.numel(),flush=True)
    # At the end of a cycle all sphere and lamp positions are back at frame zero.
    base[1].copy_(initial(full,model))
    test[1].copy_(base[1])
    ms={"full":[],"selective":[]}
    order=[("full",base[0]),("selective",test[0])]
    for i in range(1,args.cycles*N+1):
        outputs={}
        for label,render in (order if (i+(i-1)//N)%2 else reversed(order)):
            start=clock()
            im=render(i)
            dt=clock()-start
            outputs[label]=im
            ms[label].append(dt)
        assert (outputs["full"]==outputs["selective"]).all(),i
        if i%N==0:
            print(mode,i,{k:round(mean(v[-N:]),3) for k,v in ms.items()},flush=True)
    same_links(full,part,"end")
    # Independent timing of the cache step without solving or camera rendering.
    update_times={"full":[],"selective":[]}
    jobs=[("full",full,full.rebuild),("selective",part,index.update)]
    transforms=torch.tensor([pose(i,mode) for i in range(N)],device="cuda",dtype=torch.float32)
    for i in range(1,N+1):
        for key,s,update in (jobs if i%2 else reversed(jobs)):
            s.balls.copy_(transforms[i%N])
            start=clock()
            update()
            update_times[key].append(clock()-start)
    same_links(full,part,"standalone")
    summary={name:stats(v) for name,v in ms.items()}
    summary["paired_speedup"]=median(a/b for a,b in zip(ms["full"],ms["selective"]))
    summary["update_mean_ms"]={k:mean(v) for k,v in update_times.items()}
    print(mode,summary,flush=True)
    output=dict(mode=mode,spp=args.spp,tiled=not args.queue,links=full.hits.numel(),index_ms=cost,
                extra_bytes=index.bytes,candidates=candidates,changed=changed,
                verified_link_frames=len(candidates),verified_pixel_frames=len(ms["full"]),
                summary=summary,ms=ms,update_ms=update_times)
    (out/(mode+".json")).write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--spp",type=int,default=128,choices=[32,128])
    parser.add_argument("--cycles",type=int,default=3,choices=range(1,11))
    parser.add_argument("--label",default="main")
    parser.add_argument("--timing-only",action="store_true")
    parser.add_argument("--queue",action="store_true")
    args=parser.parse_args()
    kernels=compile_index()
    model=network()
    for mode in ["silver","all"]:
        benchmark(mode,kernels,model,args)

"""Moving ceiling light with matched static geometry, one transport gather per update."""
import json
from statistics import mean, median
import argparse

import torch
from PIL import Image

import resolution as res
from layouts import LayoutScene, configure
from solver import iterate

OUT = res.ROOT/"temporal"
SEED = 10138
# Motion in units of 1/144 of the wall. Frame 24 reverses direction.
POSITIONS = [min(i,48-i)*.5 for i in range(49)] + [64.,63.5,63.,62.5]
CUT = 49
TOLERANCE = 1.0


def emitter(scene, factor):
    # The footprint translates along -Z. Exact fractional patch coverage.
    n = 9*factor
    base = scene.room.pos[:,2].repeat_interleave(factor**2)
    sub = torch.arange(len(base),device="cuda") % (factor**2) // factor
    z = (base*9).floor()*factor+sub
    over = scene.faces.repeat_interleave(factor**2)==3
    x = scene.room.pos[:,0].repeat_interleave(factor**2)
    low,span,power = scene.scene[2:5]
    color = (over & (x>low[0]) & (x<low[0]+span[0]))[:,None]*power
    start = (low[2]*n).round()
    width = (span[2]*n).round()
    def sample(offset):
        a = start-offset*(n/144)
        fraction = (z+1-a).clamp(0,1) - (z+1-a-width).clamp(0,1)
        return (color*fraction[:,None])[None]
    return sample


def solve(transport,rho,emission,model,steps,initial=None):
    # F(E+X) = F(E) + F(X). Fuse direct and reflected lighting for BOTH arms.
    return iterate(lambda x:transport(emission+x),rho,torch.zeros_like(rho),
                   model,steps,initial=initial)


def predict(last,older,mode):
    if mode=="cold" or last is None:
        return None
    if mode=="predict" and older is not None:
        return (2*last-older).clamp_min(0)
    return last


def error(x,ref,view,mask):
    a=x[0,view][mask]
    return (100*(a-ref).norm()/ref.norm()).item()


def references(f,rho,view,mask,lamp,model,factor):
    # The discrete solution is linear in emission. Between adjacent lamp edges,
    # compute exact fractional-coverage references by interpolating full solves.
    stride = 16//factor
    cache={}
    for offset in POSITIONS:
        low = int(offset//stride)*stride
        for edge in ([low] if offset==low else [low,low+stride]):
            if edge in cache:
                continue
            e=lamp(edge)
            for k,x in enumerate(solve(f,rho,e,model,64),1):
                if k%8==0:
                    residual = (rho*f(e+x)-x).abs().max().item()
                    if residual<2e-6:
                        break
            else:
                raise RuntimeError((edge,residual))
            cache[edge]=x[0,view][mask]
    def at(offset):
        low=int(offset//stride)*stride
        return cache[low] if low==offset else torch.lerp(
            cache[low],cache[low+stride],(offset-low)/stride)
    return at


@torch.no_grad()
def run(layout,factor):
    configure(layout)
    scene=LayoutScene(SEED,layout)
    folder=OUT/f"{layout}_{9*factor}"
    folder.mkdir(parents=True,exist_ok=True)
    lamp=emitter(scene,factor)
    start=res.clock()
    f,rho,direct,initial_e,view,missed,hits=scene.prepare(factor)
    setup=res.clock()-start
    torch.testing.assert_close(lamp(0),initial_e)
    assert torch.equal(view//factor**2,scene.base)
    assert missed.item()<hits.numel()*1e-5
    mask=scene.faces[scene.base]!=3  # exclude the whole ceiling in every frame
    model=res.model
    first=list(solve(f,rho,initial_e,model,4))[-1]
    legacy=list(iterate(f,rho,direct,model,4))[-1]
    torch.testing.assert_close(first,legacy,rtol=1e-5,atol=1e-5)
    print(layout,factor,"setup",round(setup,2),"ms. Computing references",flush=True)
    at=references(f,rho,view,mask,lamp,model,factor)
    # Use fixed budgets, including a cold start and a forced history reset at the cut.
    cold=4 if layout=="simple" else 9
    modes={"cold":("cold",cold),"reuse":("reuse",1),"predict":("predict",1),
           "two":("predict",2)}
    rows={m:[] for m in modes}
    history={m:(None,None) for m in modes}
    for i,pos in enumerate(POSITIONS):
        order=list(modes)
        if i%2:
            order.reverse()
        for label in order:
            mode,steps=modes[label]
            last,older=history[label]
            reset=(i in (0,CUT))
            if reset:
                steps=cold
                last=older=None
            start=res.clock()
            e=lamp(pos)
            guess=predict(last,older,mode)
            for x in solve(f,rho,e,model,steps,guess):
                pass
            frame=res.display((x+e)[0,view])
            history[label]=(x,last)
            ms=res.clock()-start
            err=error(x,at(pos),view,mask)
            assert torch.isfinite(x).all()
            rows[label].append(dict(frame=i,position=pos,ms=ms,error=err,steps=steps))
            if i in (0,12,24,25,36,49):
                Image.fromarray(frame).save(folder/f"{label}_{i}.png")
        if i%12==0:
            print(layout,i,[(key,round(v[-1]["ms"],1),round(v[-1]["error"],3)) for key,v in rows.items()],flush=True)
    summaries={}
    for label,vals in rows.items():
        motion=vals[1:CUT]
        times=[r["ms"] for r in motion]
        errors=[r["error"] for r in motion]
        summaries[label]=dict(median_ms=median(times),mean_ms=mean(times),
            fps=1000/mean(times),p95_ms=sorted(times)[45],max_error=max(errors),
            mean_error=mean(errors),over_1pct=sum(e>TOLERANCE for e in errors),
            all_mean_ms=mean(v["ms"] for v in vals),after_cut_max=max(v["error"] for v in vals[CUT:]))
        print(label,summaries[label],flush=True)
    record=dict(layout=layout,n=9*factor,seed=SEED,setup_ms=setup,
                summary=summaries,frames=rows)
    (folder/"run.json").write_text(json.dumps(record,indent=2,allow_nan=False))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--grid",type=int,choices=[36,72,144],default=144)
    parser.add_argument("--layout",choices=["simple","doorway","both"],default="both")
    args=parser.parse_args()
    res.initialize()
    for name in (["simple","doorway"] if args.layout=="both" else [args.layout]):
        run(name,args.grid//9)

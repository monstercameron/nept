"""Fit bounded global light and material settings to an art-direction reference.

The entire candidate is rendered anew in WebGPU. Compare coarse spatial
illumination and regional color distributions, ignoring fine pose alignment.
There is no per-pixel adjustment, image-space mask or reference image at runtime.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter, sleep
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/".research/range-quality"
RANGES=json.loads((ROOT/os.getenv("LIGHTING_RANGES","tools/quality/ranges.json")).read_text())
DEFAULT,LOW,HIGH=np.array(list(RANGES.values())).T
# Regions in the original 1280 x 720 framing. Exclude the top right HUD.
REGIONS=[
    (176,78,1094,149), (343,0,922,78), (312,146,948,265),
    (0,167,85,594),(1192,171,1280,594), (104,101,186,370), (1091,93,1176,370),
    (191,220,338,355),(366,238,474,355),(813,246,905,354),(481,270,810,365),
    (179,379,489,485),(766,379,1105,485), (206,488,470,587),(927,485,1091,585),
    (502,475,701,620), (64,582,511,640), (972,577,1162,627),
    (684,446,967,720),(92,643,603,720),(986,640,1244,720),
    (316,352,542,400),(705,344,944,400), (500,138,618,242), (850,235,1000,347)
]

class Worker:
    def __init__(self,source,width,frames):
        self.width=width
        self.height=width*9//16
        self.proc=subprocess.Popen(["node","tools/quality/light-worker.mjs",source,str(width),str(frames)],
                                   cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def render(self,look,pose="hero",clock=0):
        line=json.dumps(dict(look=list(look),pose=pose,clock=clock))+"\n"
        self.proc.stdin.write(line.encode())
        self.proc.stdin.flush()
        size=self.width*self.height*3
        out=self.proc.stdout.read(size)
        if len(out)!=size:
            raise RuntimeError(f"Worker stopped after {len(out)} bytes")
        return Image.frombytes("RGB",(self.width,self.height),out)
    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=30)
        if self.proc.returncode:
            raise RuntimeError(f"Native worker exited with {self.proc.returncode}")

if os.getenv("DETAILED_LIGHTS")=="1":
    # Small reference regions constrain the balance of the beam ends, the
    # aisle, the far paper row, lamp housings and first-person materials.
    REGIONS.extend([
        (235,87,387,131),(878,87,1033,131),(405,87,538,131),(734,87,855,131),
        (446,302,526,352),(541,343,623,393),(658,346,762,393),(570,296,706,339),
        (294,387,332,447),(965,483,1012,541),(599,381,652,454),
        (734,456,836,557),(764,589,894,690),(335,399,459,460),
        (857,402,969,460),(582,484,661,562),(726,635,913,707),
        (247,168,294,254),(947,173,994,247),(1142,210,1164,257)
    ])

def features(im):
    small=im.resize((320,180),Image.Resampling.BOX)
    rgb=np.asarray(small,dtype=np.float32)/255.
    y=.2126*rgb[...,0]+.7152*rgb[...,1]+.0722*rgb[...,2]
    # Quantiles preserve pools of light and shadow better than the mean alone.
    stats=[]
    for x0,y0,x1,y1 in REGIONS:
        ys=slice(y0//4,y1//4)
        xs=slice(x0//4,x1//4)
        sub=rgb[ys,xs]
        l=y[ys,xs]
        color=sub.mean(axis=(0,1))
        chroma=color-color.mean()
        pct=np.percentile(l,[8,25,50,75,92])
        stats.append(np.r_[color,chroma*1.7,pct,np.std(l)*1.75])
    low=np.asarray(small.resize((32,18),Image.Resampling.BOX),dtype="f")/255.
    low[0,27:]=0.
    return np.array(stats),low

def distance(x,y):
    regions,spatial=[a-b for a,b in zip(x,y)]
    # Charbonnier error limits the contribution of mismatched moving targets.
    def penalty(v):
        return float(np.mean(np.sqrt(v*v+.0004)-.02))
    return 100.*(.62*penalty(regions)+.38*penalty(spatial))

def decode(x):
    x=np.clip(x,-1.,1.)
    return DEFAULT+x*np.where(x<0.,DEFAULT-LOW,HIGH-DEFAULT)

def save(path,body):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(body,indent=2))
    # On Windows, a short-lived reader can hold the destination open.
    for attempt in range(8):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            sleep(.025 * (attempt + 1))

def search(opt,worker,target,folder):
    rng=np.random.default_rng(opt.seed)
    dim=len(DEFAULT)
    pop=opt.population
    mu=pop//2
    weights=np.log(mu+.5)-np.log(np.arange(1,mu+1))
    weights/=weights.sum()
    mueff=1./np.sum(weights**2)
    cc=(4+mueff/dim)/(dim+4+2*mueff/dim)
    cs=(mueff+2)/(dim+mueff+5)
    c1=2/((dim+1.3)**2+mueff)
    cmu=min(1-c1,2*(mueff-2+1/mueff)/((dim+2)**2+mueff))
    damping=1+2*max(0.,np.sqrt((mueff-1)/(dim+1))-1)+cs
    expected=np.sqrt(dim)*(1-1/(4*dim)+1/(21*dim*dim))
    pc=np.zeros(dim)
    ps=np.zeros(dim)
    cov=np.eye(dim)
    mean=np.zeros(dim)
    sigma=opt.scale
    start=perf_counter()
    def evaluate(x):
        look=decode(x)
        im=worker.render(look)
        fit=distance(features(im),target)
        reg=opt.reg*np.mean(x*x)
        return dict(loss=float(fit+reg),fit=fit,look=dict(zip(RANGES,look))),im
    best,original=evaluate(mean)
    original.save(folder/"initial.png")
    repeat=worker.render(DEFAULT)
    if not np.array_equal(np.asarray(original),np.asarray(repeat)):
        raise ValueError("Trial reset did not reproduce initial render")
    print("Initial",best["fit"],"reset verified",flush=True)
    if opt.initial:
        look=json.loads(Path(opt.initial).read_text())["look"]
        diff=np.array([look[k] for k in RANGES])-DEFAULT
        mean=diff/np.where(diff<0.,DEFAULT-LOW,HIGH-DEFAULT)
        best,original=evaluate(mean)
    original.save(folder/"best.png")
    save(folder/"best.json",best)
    results=[]
    with (folder/"trials.jsonl").open("w") as trials:
        for g in range(1,opt.generations+1):
            eig,basis=np.linalg.eigh(cov)
            scale=np.sqrt(np.maximum(1.e-12,eig))
            z=rng.normal(size=(pop//2,dim))
            z=np.concatenate((z,-z))
            x=np.clip(mean+sigma*((z*scale)@basis.T),-1.,1.)
            goals=[]
            for i,candidate in enumerate(x):
                row,im=evaluate(candidate)
                goals.append(row["loss"])
                trials.write(json.dumps(dict(generation=g,index=i,**row))+"\n")
                if row["loss"]<best["loss"]:
                    best=row
                    save(folder/"best.json",best)
                    im.save(folder/"best.png")
            trials.flush()
            ids=np.argsort(goals)[:mu]
            steps=(x[ids]-mean)/sigma
            drift=weights@steps
            mean=weights@x[ids]
            white=(basis@((basis.T@drift)/scale))
            ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*mueff)*white
            good=np.linalg.norm(ps)/np.sqrt(1-(1-cs)**(2*g))<(1.4+2/(dim+1))*expected
            pc=(1-cc)*pc+float(good)*np.sqrt(cc*(2-cc)*mueff)*drift
            cov=((1-c1-cmu)*cov+c1*(np.outer(pc,pc)+(1.-float(good))*cc*(2-cc)*cov)
                 +cmu*(steps.T*weights)@steps)
            sigma*=np.exp(cs/damping*(np.linalg.norm(ps)/expected-1))
            row=dict(generation=g,seconds=round(perf_counter()-start,2),sigma=float(sigma),
                     best=best["loss"],median=float(np.median(goals)))
            results.append(row)
            save(folder/"history.json",results)
            if g==1 or g%5==0:
                print(opt.name,{k:round(v,5) for k,v in row.items()},flush=True)
            if g%10==0:
                save(folder/f"best-{g}.json",best)
    final=np.array(list(best["look"].values()))
    for pose in ("rack","near","reverse","lights","right","spinning","magazine"):
        worker.render(final,pose).save(folder/(pose+".png"))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("renderer")
    cli.add_argument("reference")
    cli.add_argument("--width",type=int,default=640)
    cli.add_argument("--frames",type=int,default=32)
    cli.add_argument("--generations",type=int,default=48)
    cli.add_argument("--population",type=int,default=20)
    cli.add_argument("--scale",type=float,default=.32)
    cli.add_argument("--reg",type=float,default=.62)
    cli.add_argument("--seed",type=int,default=7731)
    cli.add_argument("--initial")
    opt=cli.parse_args()
    assert opt.population>=4 and opt.population%2==0
    folder=DATA/opt.name
    folder.mkdir(exist_ok=True,parents=True)
    save(folder/"settings.json",{**{k:v for k,v in vars(opt).items() if k!="reference"},
          "ranges":RANGES,"regions":REGIONS})
    target=features(Image.open(opt.reference).convert("RGB"))
    worker=Worker(opt.renderer,opt.width,opt.frames)
    try:
        search(opt,worker,target,folder)
    finally:
        worker.close()

if __name__=="__main__":
    main()

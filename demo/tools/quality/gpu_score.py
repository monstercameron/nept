"""Vectorized mirror of score.py for long HD captures, bounded in VRAM."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from score import data, read, check_scene

@torch.no_grad()
def score(video, reference, chunk=8):
    if video.shape != reference.shape:
        raise ValueError("Mismatched reference shape")
    def luma(x):
        return x[...,0]*.2126+x[...,1]*.7152+x[...,2]*.0722
    def tensor(x):
        return torch.from_numpy(np.array(x)).to("cuda",dtype=torch.float32)
    def rmse(x):
        return x.square().mean().sqrt()
    values=[]
    prior=None
    for i in range(0,len(video),chunk):
        actual=tensor(video[i:i+chunk])
        ref=tensor(reference[i:i+chunk])
        delta=actual-ref
        residual=luma(delta)
        source=luma(actual)
        target=luma(ref)
        dx=residual.diff(dim=2)
        dy=residual.diff(dim=1)
        grad=target.diff(dim=2).abs()
        edge=grad>18.
        t=torch.stack((residual,source),-1)
        dt=(torch.cat((prior,t),0) if prior is not None else t).diff(dim=0)
        prior=t[-1:].clone()
        values.append(torch.stack([
            delta.square().sum()/3,delta.abs().sum()/3,residual.square().sum(),
            dt[...,0].square().sum(),dt[...,1].abs().sum(),(dx.square()*edge).sum(),edge.sum(),
            source.diff(dim=2).abs().sum(),grad.sum(),dx.square().sum(),dy.square().sum(),
            residual[:,2*source.shape[1]//3:].square().sum(),(residual.abs()>20).float().sum(),
            residual.square().mean(dim=(1,2)).max()]))
    counts=torch.stack(values).double().cpu().numpy()
    sums=counts.sum(axis=0)
    t,h,w,_=video.shape
    n=t*h*w
    def rms(i,count=n):
        return float(np.sqrt(sums[i]/count))
    return dict(rgb=rms(0),mae=sums[1]/n,luma=rms(2),temporal=rms(3,n-h*w),delta=sums[4]/(n-h*w),
        edge=rms(5,sums[6]),detail=sums[7]/sums[8],gradient=.5*(rms(9,n-t*h)+rms(10,n-t*w)),
        bottom=rms(11,t*w*(h-2*h//3)),outliers=sums[12]*100/n,peak_frame=float(np.sqrt(counts[:,-1].max())))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("reference")
    cli.add_argument("tags",nargs="+")
    args=cli.parse_args()
    for tag in args.tags:
        check_scene(tag, args.reference)
        folder=data/tag
        t=perf_counter()
        report={}
        for path in sorted(folder.glob("*.rgb")):
            report[path.stem]=score(read(tag,path.stem),read(args.reference,path.stem))
        if not report:
            raise ValueError("No candidate frames in "+str(folder))
        report["mean"]={k:float(np.mean([v[k] for v in report.values()])) for k in next(iter(report.values()))}
        (folder/"metrics.json").write_text(json.dumps(report,indent=2))
        print(tag,round(perf_counter()-t,2),{k:round(v,4) for k,v in report["mean"].items()},flush=True)

if __name__=="__main__":
    main()

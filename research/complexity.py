"""Matched simple, multi-plinth and divided-room transfer experiment."""
import csv
import json
from statistics import median

import numpy as np
import torch
from PIL import Image

import resolution as res
from controls import controls
from layouts import configure, LayoutScene
from solver import iterate, relative, reference
from ablation import converged

OUT=res.ROOT/"complexity"
SEEDS=(10138,80722)
LAYOUTS=("simple","gallery","doorway")


def save_control_images(folder,seed):
    name="results" if seed==10138 else "validation"
    archive=res.ROOT/"runs/2026-12-25-004/ablation"/name
    for key in ("nept","frozen","uniform"):
        with Image.open(archive/(key+".png")) as im:
            im.save(folder/(key+".png"))
    info=json.loads((archive/"run.json").read_text())
    with Image.open(res.ROOT/"runs/2026-12-25-003/resolution"/name/"reference.png") as im:
        im.save(folder/"reference.png")
    (folder/"run.json").write_text(json.dumps(info,indent=2))


@torch.no_grad()
def dense_tests(layout,methods):
    # Identical light footprints, wall albedos and object albedos across layouts.
    # The best comparison for the geometry change is gallery versus doorway.
    cases=[]
    for seed in range(220123,220187):
        s=LayoutScene(seed,layout)
        _,rho,direct,e,_,missed,hits=s.prepare(1)
        assert missed.item()<30
        n=hits.shape[0]
        f=torch.zeros(n,n+1,device="cuda")
        f.scatter_add_(1,hits.long()+1,torch.ones_like(hits,dtype=torch.float))
        f=torch.nn.functional.normalize(f[:,1:],p=1,dim=1)
        torch.testing.assert_close(f.sum(1),torch.ones(n,device="cuda"))
        torch.testing.assert_close(rho[0]*(f@e[0]),direct[0],atol=5e-6,rtol=1e-5)
        cases.append((f,rho[0],direct[0]))
    data=tuple(torch.stack(group) for group in zip(*cases))
    ref=reference(*data)
    with (OUT/layout/"dense.csv").open("w",newline="") as handle:
        w=csv.writer(handle)
        w.writerow(["seed","step","method","patch_percent"])
        for key,method in methods.items():
            for k,x in enumerate(iterate(*data,method,12),1):
                err=100*relative(x-ref,ref)
                assert torch.isfinite(err).all()
                if k==4:
                    print(layout,key,round(err.mean().item(),4),flush=True)
                w.writerows([seed,k,key,v] for seed,v in enumerate(err.tolist(),220123))


@torch.no_grad()
def test(layout,seed,methods):
    out=OUT/layout/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    if layout=="simple":
        save_control_images(out,seed)
        return
    s=LayoutScene(seed,layout)
    image,camera_ref,stats=s.classic(8192,offset=4096)
    assert torch.isfinite(camera_ref).all() and camera_ref.min()>=0
    Image.fromarray(image).save(out/"reference.png")
    start=res.clock()
    f,rho,direct,e,view,missed,hits=s.prepare(16)
    cost=res.clock()-start
    assert torch.equal(view//256,s.base)
    assert missed.item()<1e-5*hits.numel()
    torch.testing.assert_close(f(torch.ones_like(e)),torch.ones_like(e))
    mask=e[0,view][:,:,0]==0
    data=f,rho,direct
    ref,steps,residual=converged(data)
    def camera(x):
        return 100*((x[0,view][mask]-camera_ref[mask]).norm()/camera_ref[mask].norm()).item()
    info=dict(seed=seed,layout=layout,patches=rho.shape[1],misses=missed.item(),
              setup_ms=cost,ref_ms=stats["total_ms"],ref_iterations=steps,
              ref_camera_percent=camera(ref),max_residual=residual,methods={})
    print(layout,seed,"reference",steps,info["ref_camera_percent"],flush=True)
    for key,method in methods.items():
        curve=[]
        for k,x in enumerate(iterate(*data,method,12),1):
            assert torch.isfinite(x).all()
            curve.append(dict(step=k,patch_percent=100*relative(x-ref,ref).item(),camera_percent=camera(x)))
            if k==4:
                im=res.display((x+e)[0,view])
                Image.fromarray(im).save(out/(key+".png"))
        info["methods"][key]=dict(curve=curve,ms=[])
        print(layout,seed,key,curve[3],flush=True)
    path=out/"run.json"
    path.write_text(json.dumps(info,indent=2))
    for i in range(7):
        for key in (["nept","frozen"] if i%2 else ["frozen","nept"]):
            start=res.clock()
            y=list(iterate(*data,methods[key],4))[-1]
            duration=res.clock()-start
            if i:
                info["methods"][key]["ms"].append(duration)
    for key in ("nept","frozen"):
        info["methods"][key]["median_ms"]=median(info["methods"][key]["ms"])
    path.write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    res.initialize()
    choices=controls(res.model)
    methods={k:choices[k] for k in ("uniform","frozen","nept")}
    for layout in LAYOUTS:
        (OUT/layout).mkdir(parents=True,exist_ok=True)
        configure(layout)
        dense_tests(layout,methods)
        for seed in SEEDS:
            test(layout,seed,methods)

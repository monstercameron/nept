"""Compare update rules with identical light paths and identical inputs."""
import csv
import json
import random
from statistics import median

import torch
from PIL import Image

import resolution as res
from controls import OUT, HORIZON, controls
from experiment import dataset
from solver import iterate, reference, relative


@torch.no_grad()
def test_batch(methods):
    # Third batch has seeds not used in the previous experiments.
    with (OUT/"patches.csv").open("w",newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["seed","scene","method","step","patch_percent"])
        for seed,count in [(10123,16),(80707,16),(150123,32)]:
            data,_,_ = dataset(9,count,4096,seed,"cuda")
            ref = reference(*data)
            for name,method in methods.items():
                errs = torch.stack([relative(x-ref,ref) for x in iterate(*data,method,HORIZON)])
                assert torch.isfinite(errs).all()
                for k,values in enumerate((100*errs).tolist(),1):
                    w.writerows([seed,i,name,k,e] for i,e in enumerate(values))
                print(seed,name,"4-step patch error",round(errs[3].mean().item()*100,4),flush=True)


def converged(data):
    f,rho,direct = data
    for k,y in enumerate(iterate(*data,"uniform",80),1):
        if k%8==0:
            residual = (direct + rho*f(y) - y).abs().max().item()
            if residual < 2e-6:
                return y,k,residual
    raise ValueError("Patch reference did not converge")


@torch.no_grad()
def high_res(seed,folder,methods):
    out = OUT/folder
    out.mkdir(exist_ok=True)
    scene = res.Scene(seed)
    _,camera_ref,_ = scene.classic(8192,offset=4096)
    # Exactly one hit list for this room. The recorded version counter must
    # remain unchanged throughout scoring and timing.
    f,rho,direct,e,view,missed,hits = scene.prepare(16)
    version = hits._version
    assert torch.equal(view//256, scene.base)
    assert missed.item()<1e-5*hits.numel()
    data = f,rho,direct
    mask = e[0,view][:,:,0] == 0
    ref,iterations,residual = converged(data)
    def image_error(x):
        return 100*((x[0,view][mask]-camera_ref[mask]).norm()/camera_ref[mask].norm()).item()
    info = dict(seed=seed,ref_iterations=iterations,max_residual=residual,
                ref_camera_percent=image_error(ref),misses=missed.item(),methods={})
    print(folder,"converged",iterations,residual,"image error",info["ref_camera_percent"],flush=True)
    todo = set()
    for name,method in methods.items():
        entries = []
        for k,x in enumerate(iterate(*data,method,HORIZON),1):
            patch = 100*relative(x-ref,ref).item()
            camera = image_error(x)
            assert torch.isfinite(x).all()
            entries.append(dict(step=k,patch_percent=patch,camera_percent=camera))
            if k==4:
                im = Image.fromarray(res.display((x+e)[0,view]))
                im.save(out/(name+".png"))
                if name=="nept":
                    archive = res.ROOT/"runs/2026-12-25-003/resolution"/folder/"nept_144.png"
                    assert im.tobytes()==Image.open(archive).tobytes()
        target = next((v["step"] for v in entries if v["camera_percent"]<=1.5),None)
        info["methods"][name] = dict(curve=entries,target=target,times={})
        todo.add((name,4))
        if target is not None:
            todo.add((name,target))
        print(name, "4 steps",entries[3],"first <=1.5%",target,flush=True)
    def save():
        (out/"run.json").write_text(json.dumps(info,indent=2,allow_nan=False))
    save()
    # Measure complete solves without scoring, using the same cached data.
    # Alternate the order across trials to distribute clock and load changes.
    rng = random.Random(seed)
    order = sorted(todo)
    for trial in range(8):
        rng.shuffle(order)
        for name,k in order:
            start = res.clock()
            y = list(iterate(*data,methods[name],k))[-1]
            elapsed = res.clock()-start
            if trial:
                timings = info["methods"][name]["times"].setdefault(str(k),[])
                timings.append(elapsed)
    assert hits._version==version
    save()
    for name,m in info["methods"].items():
        print(folder,name, {k:round(median(v),2) for k,v in m["times"].items()},flush=True)


if __name__=="__main__":
    res.initialize()
    methods = controls(res.model)
    test_batch(methods)
    for seed,folder in [(10138,"results"),(80722,"validation")]:
        high_res(seed,folder,methods)

"""Interleaved end-to-end comparison of finalists, controls and the current renderer."""
import argparse
import json
from statistics import mean

import numpy as np
import torch
from PIL import Image

from adaptive import camera, compile_view
from cornell import Cornell, clock, display_rgb, network
from motion_model import load, prepare
from moving_objects import N, capture, lamp_position, make_lamp, solve
from reconstruct import Reconstruction, SIZE, compile_kernels
from reconstruction_bench import rms
from selective import PathIndex, compile_index
from selective_bench import stats
from shape_runtime import OUT, ShapeCamera

OPTIONS = {
    "current": ("baseline", 1., False),
    "cache_only": ("baseline", 1., True),
    "fixed": ("fixed", 1., True),
    "network_only": ("8_8_4_1", 1., False),
    "single": ("8_16_1", 1., True),
    "deep_only": ("4_12_6_1", 1., False),
    "lean": ("8_16_8_1", .85, True),
    "compact": ("8_8_4_1", .85, True),
    "balanced": ("8_8_4_1", 1., True),
    "original_inputs": ("4_12_6_1", 1., True),
    "wide": ("8_64_32_16_1", 1., True),
}


@torch.no_grad()
def run(keys, substeps, cycles, label):
    setup = clock()
    model, motion = network(), load()
    kernels, view = compile_index(), compile_view()
    jobs = {}
    for key in keys:
        s = Cornell(8,1024)
        s.setup()
        idx = PathIndex(s, kernels, [0,1,2,3])
        lamp = make_lamp(s)
        initial = list(solve(s.transport,s.rho,s.e,model,6))[-1]
        draw = (Reconstruction(s, compile_kernels()) if key=="current" else
                ShapeCamera(s, *OPTIONS[key]))
        render, x = capture(s,model,lamp,256,"all",initial,idx.update,
                            coefficients=prepare(motion,s.rho),camera=draw,size=SIZE,
                            substeps=substeps)
        draw.reset()
        jobs[key] = s, render, x, lamp, draw
        print("ready",key,round((clock()-setup)/1000,1),flush=True)
    s, _, _, lamp, base = jobs["current"]
    length = N*substeps
    seed = 5007 if substeps==1 else 7921
    independent = torch.quasirandom.SobolEngine(4,scramble=True,seed=seed).draw(4096).cuda()
    reference = camera(s,view,4096)
    # Different, fractional motion poses for the independent confirmation.
    frames = ({24,25,36,37,48,49,71,72,73,88,89,96,97,120,121,143,144} if substeps==1
              else {int(k*substeps)+j for k in (21,42,61,78,91,110,127,136) for j in (1,2)})
    quality = {k:[] for k in keys}
    times = {k:[] for k in keys}
    prior, previous, prior_metal = {}, -2, None
    for i in range(1,length+1):
        images = {key:job[1](i) for key,job in jobs.items()}
        if i in frames:
            e = lamp(lamp_position(i/substeps))
            ref = list(solve(s.transport,s.rho,e,model,24))[-1]
            assert (s.rho*s.transport(e+ref)-ref).abs().max().item()<2e-6
            sequence = s.sequence
            s.sequence = independent
            target = display_rgb(reference(SIZE,4096,ref/s.rho)).cpu().numpy()
            s.sequence = sequence
            tags = base.tags.cpu().numpy()
            rough = (tags>0)&(tags!=3)
            exposed = prior_metal & (tags==0)
            if i==min(frames)+1:
                Image.fromarray(target).save(OUT/f"{label}_ref.png")
            for key,(_,_,x,_,draw) in jobs.items():
                assert torch.equal(x,jobs["current"][2])
                assert torch.equal(base.tags, draw.tags)
                diff = images[key].astype(np.float32)-target
                budgets = draw.budget.cpu().numpy()
                row = dict(frame=i, rmse=rms(diff),rough=rms(diff[rough]),
                           exposed=rms(diff[exposed]) if exposed.any() else None,
                           rough_spp=float(budgets[rough].mean()),
                           cached=float((budgets==0).mean()))
                if i==previous+1:
                    row["change"] = rms((diff-prior[key])[rough])
                if key=="cache_only":
                    row["cache_max"] = int(np.max(np.abs(images[key].astype(int)-images["current"])))
                    assert row["cache_max"]<=1, row
                if i==min(frames)+1:
                    Image.fromarray(images[key]).save(OUT/f"{label}_{key}.png")
                quality[key].append(row)
                prior[key] = diff
            previous = i
        if i+1 in frames:
            prior_metal = (base.tags!=0).cpu().numpy()
    summary = {}
    for key, rows in quality.items():
        summary[key] = {k:mean(r[k] for r in rows if r.get(k) is not None)
                        for k in ("rmse","rough","change","exposed","rough_spp","cached")}
        print(key,summary[key],flush=True)
    for i in range(1,cycles*length+1):
        offset = i%len(keys)
        order = keys[offset:]+keys[:offset]
        for key in order if ((i-1)//length)%2==0 else reversed(order):
            start = clock()
            jobs[key][1](i)
            times[key].append(clock()-start)
    for key in keys:
        summary[key].update(stats(times[key]))
        summary[key]["cycle_fps"] = [1000/mean(times[key][i:i+length])
                                      for i in range(0,cycles*length,length)]
        print(key,summary[key]["fps"],summary[key]["p95_ms"],flush=True)
    (OUT/f"{label}.json").write_text(json.dumps(dict(substeps=substeps,seed=seed,
        methods={k:OPTIONS[k] for k in keys},summary=summary,quality=quality,ms=times),
        indent=2,allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods",nargs="+",choices=list(OPTIONS),default=list(OPTIONS))
    parser.add_argument("--substeps",type=int,default=1,choices=(1,2,4))
    parser.add_argument("--cycles",type=int,default=2)
    parser.add_argument("--label",default="finalists")
    args=parser.parse_args()
    run(args.methods,args.substeps,args.cycles,args.label)

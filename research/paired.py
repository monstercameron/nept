"""Paired solver timings on one cached hit list per scene, with a replay check."""
import json
from statistics import median

import torch
import resolution as res
from controls import OUT, controls
from solver import iterate


@torch.no_grad()
def run(seed,folder):
    scene = res.Scene(seed)
    data = scene.prepare(16)[:3]
    methods = controls(res.model)
    # Capture the exact, scene-dependent per-channel triples for four updates.
    # Oracle replay is a diagnostic. It cannot be computed on a new room
    # without performing the neural solve at least once.
    coefficients = []
    def capture(module,inputs,output):
        a,b,c = output.tanh().unbind(-1)
        coefficients.append((1+.65*a,.65*b,.5+.8*c))
    def replay(r,prev,step,rho,coarse,k):
        a,b,c = coefficients[k]
        return a*r+b*step+c*coarse
    hook = res.model.net.register_forward_hook(capture)
    target = list(iterate(*data,res.model,4))[-1]
    hook.remove()
    actual = list(iterate(*data,replay,4))[-1]
    torch.testing.assert_close(target,actual,atol=0,rtol=0)
    jobs = {"nept4":(res.model,4), "replay4":(replay,4),
            "frozen4":(methods["frozen"],4), "uniform5":("uniform",5)}
    values = {k:[] for k in jobs}
    for i in range(11):
        # Alternate forward/reverse order, with the first round for warm-up.
        for label in (list(jobs) if i%2==0 else reversed(jobs)):
            method,steps = jobs[label]
            start = res.clock()
            x = list(iterate(*data,method,steps))[-1]
            elapsed = res.clock()-start
            if i:
                values[label].append(elapsed)
    ratios = {k:median(a/b for a,b in zip(values["nept4"],times))
              for k,times in values.items()}
    record = dict(seed=seed,ms=values,median_ms={k:median(v) for k,v in values.items()},
                  median_paired_nept_ratio=ratios,exact_replay=True,
                  triples=torch.stack([torch.stack(v) for v in coefficients]).squeeze().tolist())
    (OUT/folder/"paired.json").write_text(json.dumps(record,indent=2))
    print(folder,record["median_ms"],ratios,flush=True)


if __name__=="__main__":
    res.initialize()
    run(10138,"results")
    run(80722,"validation")

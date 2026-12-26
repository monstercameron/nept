"""Reproduce the matched renders and measure time to an exploratory 2% target."""
import json
from statistics import median
import torch
from PIL import Image
from complexity import OUT, SEEDS, LAYOUTS, configure, LayoutScene, res, controls, iterate


@torch.no_grad()
def run(layout,seed,methods):
    out=OUT/layout/str(seed)
    info=json.loads((out/"run.json").read_text())
    scene=LayoutScene(seed,layout)
    data=scene.prepare(16)
    for key,method in methods.items():
        for k,x in enumerate(iterate(*data[:3],method,12),1):
            if k in (4,8,12):
                im=Image.fromarray(res.display((data[3]+x)[0,data[4]]))
                if k==4:
                    assert im.tobytes()==Image.open(out/(key+".png")).tobytes()
                else:
                    im.save(out/f"{key}_{k}.png")
    del data
    if layout!="doorway":
        return
    steps={key:next(r["step"] for r in info["methods"][key]["curve"]
                    if r["camera_percent"]<=2.) for key in methods}
    elapsed={key:[] for key in methods}
    keys=list(methods)
    for trial in range(7):
        for key in (keys if trial%2 else reversed(keys)):
            start=res.clock()
            f,rho,direct,e,view,miss,hits=scene.prepare(16)
            x=list(iterate(f,rho,direct,methods[key],steps[key]))[-1]
            image=res.display((e+x)[0,view])
            duration=res.clock()-start
            if trial:
                elapsed[key].append(duration)
            assert miss.item()==info["misses"]
            del f,hits
    ratios=[a/b for a,b in zip(elapsed["nept"],elapsed["frozen"])]
    record=dict(steps=steps,times_ms=elapsed,median_ms={k:median(v) for k,v in elapsed.items()},
                paired_ratio=median(ratios),adaptive_faster=sum(r<1 for r in ratios))
    (out/"target.json").write_text(json.dumps(record,indent=2))
    print(seed,record,flush=True)


if __name__=="__main__":
    res.initialize()
    choices=controls(res.model)
    for layout in LAYOUTS:
        configure(layout)
        for seed in SEEDS:
            run(layout,seed,{k:choices[k] for k in ("nept","frozen")})

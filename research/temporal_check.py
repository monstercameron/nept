"""Compare saved display frames to independent path traces, outside the benchmark."""
import json

import numpy as np
from PIL import Image
import torch

import resolution as res
from layouts import configure, LayoutScene
from temporal import SEED, OUT, POSITIONS


@torch.no_grad()
def run():
    res.initialize()
    scores={}
    for layout in ("simple","doorway"):
        configure(layout)
        scene=LayoutScene(SEED,layout)
        z=scene.scene[2,2].clone()
        for i in (0,24,25):
            scene.scene[2,2]=z-POSITIONS[i]/144
            # At the turn the lamp fully covers an integer number of patches.
            # On the next frame it lies halfway across a fine-grid patch.
            target,_,_=scene.classic(8192,4096)
            if i==0:
                old=Image.open(res.ROOT/"complexity"/layout/str(SEED)/"reference.png")
                assert target.tobytes()==old.tobytes()
            Image.fromarray(target).save(OUT/f"{layout}_reference_{i}.png")
            for n in (36,72,144):
                folder=OUT/f"{layout}_{n}_graph"
                item={}
                for mode in ("cold","temporal"):
                    frame=np.asarray(Image.open(folder/f"{mode}_{i}.png"),dtype=float)
                    item[mode]=float(np.abs(frame-target).mean())
                scores[f"{layout}_{n}_{i}"]=item
            print(layout,i,flush=True)
    (OUT/"display_errors.json").write_text(json.dumps(scores,indent=2))


if __name__=="__main__":
    run()

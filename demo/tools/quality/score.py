"""Frame-aligned display and temporal errors against a denser NePT render."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
import argparse

root=Path(__file__).resolve().parents[2]
data=root/".research/range-quality"

def read(tag,clip):
    p=data/tag
    info=json.loads((p/"capture.json").read_text())
    shape=(info["frames"],info["height"],info["width"],3)
    return np.memmap(p/(clip+".rgb"),dtype="u1",mode="r",shape=shape)

def check_scene(tag, reference):
    a, b = [json.loads((data / name / "capture.json").read_text()) for name in (tag, reference)]
    for key, default in (("scene", "base"), ("off", 0), ("meshHash", None)):
        if a.get(key, default) != b.get(key, default):
            raise ValueError(f"Incompatible captures: {key}")


def luma(im):
    return im[...,0]*.2126 + im[...,1]*.7152 + im[...,2]*.0722

def score(cand,ref):
    if cand.shape!=ref.shape:
        raise ValueError("Unmatched frames")
    # Errors in the first derivative expose temporal noise while accounting
    # for camera, prop and weapon motion in the underlying image.
    x=cand.astype("f")
    y=ref.astype("f")
    residual=x-y
    l=luma(residual)
    dx=np.diff(l,axis=2)
    dy=np.diff(l,axis=1)
    dt=np.diff(l,axis=0)
    edge=np.abs(np.diff(luma(y),axis=2))>18
    def rmse(v):
        return float(np.sqrt(np.mean(v*v,dtype=np.float64)))
    def mae(v):
        return float(np.mean(np.abs(v),dtype=np.float64))
    def contrast(z):
        return mae(np.diff(luma(z),axis=2))
    return dict(rgb=rmse(residual),mae=mae(residual),luma=rmse(l),temporal=rmse(dt),
                delta=mae(np.diff(luma(x),axis=0)),edge=rmse(dx[edge]),
                detail=contrast(x)/contrast(y),gradient=.5*(rmse(dx)+rmse(dy)),
                bottom=rmse(l[:,2*x.shape[1]//3:]),outliers=float(np.mean(abs(l)>20)*100),
                peak_frame=max(map(rmse,l)))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    cli.add_argument("reference")
    cli.add_argument("--paths",nargs="+")
    cli.add_argument("--snapshot",type=int)
    opt=cli.parse_args()
    check_scene(opt.tag, opt.reference)
    folder=data/opt.tag
    report={}
    for name in opt.paths or sorted(f.stem for f in folder.glob("*.rgb")):
        x,y=read(opt.tag,name),read(opt.reference,name)
        report[name]=score(x,y)
        if opt.snapshot is not None:
            a,b=x[opt.snapshot],y[opt.snapshot]
            diff=np.clip(4*abs(a.astype('f')-b),0,255).astype("u1")
            Image.fromarray(np.concatenate([a,b,diff])).save(folder/(name+".png"))
    report["mean"]={k:float(np.mean([v[k] for v in report.values()])) for k in next(iter(report.values()))}
    (folder/"metrics.json").write_text(json.dumps(report,indent=2))
    print("clip         RGB  time   edge  detail  floor    MAE   >20%")
    for k,v in report.items():
        print(f"{k:10s}", " ".join(f"{v[c]:6.3f}" for c in ["rgb","temporal","edge","detail","bottom","mae","outliers"]))

if __name__=="__main__":
    main()

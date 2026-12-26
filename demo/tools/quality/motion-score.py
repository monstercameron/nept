"""Inspect temporal response on a 96-frame sequence with an independent solve."""
import argparse
import json
import numpy as np
from score import data, read, luma, check_scene

def rms(x):
    return float(np.sqrt(np.square(x).mean(dtype=np.float64))) if x.size else None

def mean(x):
    return float(np.mean(x,dtype=np.float64)) if x.size else None

def series(tag,truth,path):
    raw = read(tag,path)
    ref = read(truth,path)
    if raw.shape != ref.shape or len(raw)!=96:
        raise ValueError('Expected 96 aligned frames')
    # Use signed display luma for differences to avoid RGB outliers dominating.
    y = luma(ref.astype('f'))
    x = luma(raw.astype('f'))
    delta = x-y
    change = np.diff(y,axis=0)
    residual = np.diff(delta,axis=0)
    quiet = np.abs(change)<.5
    result = dict(rmse=rms(delta),temporal=rms(residual),
                  quiet=rms(residual[quiet]),quiet_pct=100.*mean(quiet))
    if path in ('slider','vanish'):
        # Native acceptance views at the near table. Includes affected wood
        # and silhouettes while excluding the animated targets in the distance.
        h,w=delta.shape[1:]
        region=np.s_[:,int(h*.32):int(h*.77),int(w*.10):int(w*.83)]
        x,y,delta=x[region],y[region],delta[region]
    if path=='vanish':
        # Select pixels where the change persists in a subsequent frame.
        for frame,key in ((19,'removed'),(61,'returned')):
            jump=y[frame]-y[frame-1]
            changed=(np.abs(jump)>10.) & (np.abs(y[frame+3]-y[frame])<2.)
            result[key]=[dict(age=k,rmse=rms(delta[frame+k][changed]),
                              mae=mean(np.abs(delta[frame+k][changed]))) for k in [0,1,2,4,8,16,24,32]]
    if path=='brake':
        result['stop']=[dict(age=k,rmse=rms(delta[27+k])) for k in [0,1,2,4,8,16,24]]
    for lag in (1,4,8):
        trail=y[:-lag]-y[lag:]
        gate=np.abs(trail)>12.
        a=trail[gate].astype('f8')
        b=delta[lag:][gate].astype('f8')
        # Positive projection indicates residuals in the direction of the
        # previous image. It also captures some blur and sampling mismatch.
        result['lag'+str(lag)]=dict(pixels=len(a),rmse=rms(b),mae=mean(np.abs(b)),
                                    projection=float(np.sum(a*b)/np.sum(a*a)) if len(a) else None)
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag',nargs='+')
    cli.add_argument('--reference',default='stress-truth')
    cli.add_argument('--paths',nargs='+')
    options=cli.parse_args()
    for name in options.tag:
        check_scene(name, options.reference)
        report={}
        paths=options.paths or sorted(f.stem for f in (data/name).glob('*.rgb'))
        for path in paths:
            row=series(name,options.reference,path)
            report[path]=row
            print(name,path,'luma, derivative, quiet, lag1, lag4, lag4 projection',
                  *(round(v,4) if v is not None else None for v in
                  [row['rmse'],row['temporal'],row['quiet'],row['lag1']['rmse'],
                   row['lag4']['rmse'],row['lag4']['projection']]),flush=True)
        (data/name/'motion.json').write_text(json.dumps(report,indent=2))

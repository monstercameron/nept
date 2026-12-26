"""Compare dark and relit states with their converged images and area-ray shadow samples."""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image

def mean(a):
    return float(np.mean(a,dtype=np.float64)) if a.size else None

def rms(a):
    return float(np.sqrt(mean(np.square(a)))) if a.size else None

def analyze(root,settings,index):
    w,h=settings['width'],settings['height']
    n,window=settings['settle'],settings['noise']
    weights=np.array([.2126,.7152,.0722],np.float32)
    if settings['order']=='BGRA':weights=weights[::-1]
    def image(phase,i):
        return np.fromfile(root/f'{index}-{phase}-{i}.rgba','u1').reshape(h,w,4)[:,:,:3]
    def luma(phase,i):
        return np.einsum('ijk,k->ij',image(phase,i),weights)
    def shadows(phase,i):
        a=np.fromfile(root/f'{index}-{phase}-{i}.shadows','<f2').reshape(h,w,2).astype('f')
        return a[:,:,0]-1.,a[:,:,1]
    def stats(phase):
        y=np.stack([luma(phase,i) for i in range(n-window,n)])
        avg=y.mean(0)
        sd=y.std(0)
        span=y.max(0)-y.min(0)
        estimate,truth=shadows(phase,n-1)
        mask=estimate>=0
        diff=estimate[mask]-truth[mask]
        return avg,truth,mask,dict(meanLuma=mean(avg),rmsSD=rms(sd),
            over1SDPct=100*mean(sd>1),range5Pct=100*mean(span>5),p99SD=float(np.quantile(sd,.99)),
            receiverPixels=int(mask.sum()),shadowRMSE=rms(diff),shadowMAE=mean(np.abs(diff)),
            occludedPct=100*mean(truth[mask]>.05) if mask.any() else 0.)
    states={key:stats(key) for key in ['on','off','back']}
    on,off,back=[states[k][0] for k in states]
    # Fix the response mask using the settled references, never the candidate.
    change=np.abs(on-off)
    local=np.minimum(change,np.abs(back-off))>=8
    quiet=change<1
    row=dict(id=index,strip=settings['lights'][index]['strip'],states={k:v[3] for k,v in states.items()},
        darkening=mean(on-off),localDarkening=mean((on-off)[local]),changedPct=100*mean(local),
        recoveredRMSE=rms(on-back),phases={})
    for phase,before in [('off','on'),('back','off')]:
        target,oracle,mask,_=states[phase]
        ref,orig,old_mask,_=states[before]
        moving=(np.abs(oracle-orig)>=.10)&(mask|old_mask)
        frames={}
        for i in settings['keys']:
            current=luma(phase,i)
            pred,now=shadows(phase,i)
            pred=np.maximum(pred,0.)
            err=current-target
            frames[i]=dict(rmse=rms(err),localMAE=mean(np.abs(err[local])),quietMAE=mean(np.abs(err[quiet])),
                response=1-mean(np.abs(err[local]))/mean(np.abs((target-ref)[local])) if local.sum()>=100 else None,
                shadowRMSE=rms((pred-oracle)[mask]),movedMAE=mean(np.abs((pred-oracle)[moving])),
                instantShadowRMSE=rms((pred-now)[mask]) if i==0 else None)
        row['phases'][phase]=dict(changedShadowPixels=int(moving.sum()),frames=frames)
    picked=[image(phase,n-1) for phase in ('on','off')]
    if settings['order']=='BGRA':picked=[x[:,:,::-1] for x in picked]
    delta=np.clip(change*4,0,255).astype('u1')
    vis=np.clip(np.abs(states['on'][1]-states['off'][1])*255,0,255).astype('u1')
    panel=np.vstack([np.hstack(picked),np.hstack([np.repeat(x[:,:,None],3,2) for x in (delta,vis)])])
    Image.fromarray(panel).save(root/f'compare-{index}.png')
    return row

def avg(values):
    valid=[v for v in values if v is not None]
    return round(sum(valid)/len(valid),7) if valid else None

def summarize(rows):
    result={k:avg(r[k] for r in rows) for k in ['darkening','localDarkening','changedPct','recoveredRMSE']}
    result['count']=len(rows)
    result['states']={p:{k:avg(r['states'][p][k] for r in rows) for k in rows[0]['states'][p]} for p in rows[0]['states']}
    result['timing']={}
    for phase in ['off','back']:
        samples=[r['phases'][phase]['frames'] for r in rows]
        result['timing'][phase]={i:{k:avg(s[i][k] for s in samples) for k in samples[0][i]} for i in samples[0]}
    return result

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    args=cli.parse_args()
    root=Path('.research/range-quality')/args.tag
    settings=json.loads((root/'settings.json').read_text())
    rows=[]
    for i in range(len(settings['lights'])):
        if not (root/f'{i}-done.json').exists():continue
        data=root/f'{i}-score.json'
        if data.exists():
            row=json.loads(data.read_text())
            for p in row['phases'].values():p['frames']={int(k):v for k,v in p['frames'].items()}
        else:
            row=analyze(root,settings,i)
            data.write_text(json.dumps(row,indent=2))
        rows.append(row)
    if not rows:raise RuntimeError('No complete events')
    report=summarize(rows)
    (root/'outages.json').write_text(json.dumps(dict(config=settings,summary=report,events=rows),indent=2,allow_nan=False))
    print('Averages over',len(rows),'seeded cut poses',report['changedPct'],'% affected')
    for k,v in report['states'].items():print(k,v)
    for p,values in report['timing'].items():
        for i in [0,3,15,63]:
            if i in values:print(p,i,values[i])

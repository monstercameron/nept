"""Compare 30 Hz presentation to integrated subframe poses in display light."""
from pathlib import Path
import json, sys
import numpy as np
from PIL import Image

root=Path(sys.argv[1])
cfg=json.loads((root/'shutter.json').read_text())
w,h=cfg['width'],cfg['height']
def load(stem,ext):
    channels=4 if ext=='blur' else 3
    im=np.fromfile(root/(stem+'.'+ext),'u1').reshape(h,w,channels)[:,:,:3]
    return im[:,:,::-1] if channels==4 and cfg['bgra'] else im
def scores(images):
    a=np.asarray(images,dtype='f4')
    error=(a[:2]-a[2])**2
    return np.sqrt(error.mean((1,2,3)))
report={}
for key in cfg['keys']:
    rows=[]
    for i in range(cfg['frames']):
        stem=key+'-'+str(i)
        ims=[load(stem,ext) for ext in ['still','blur','ref']]
        if i==cfg['frames']//2:
            for name,image in zip(['sharp','blur','ref'],ims):
                Image.fromarray(image).save(root/(key+'-'+name+'.png'))
        rows.append(scores(ims))
    sharp,blur=np.sqrt(np.mean(np.square(rows),axis=0)).tolist()
    report[key]=dict(sharp=sharp,blur=blur)
    print(f'{key:12} {sharp:6.3f} {blur:6.3f}')
(root/'shutter-error.json').write_text(json.dumps(report,indent=2)+'\n')

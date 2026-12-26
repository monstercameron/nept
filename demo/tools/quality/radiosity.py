"""Measure the diffuse field on matching non-emissive surfaces in world space."""
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

root = Path(sys.argv[1])
name = sys.argv[2]
config = json.loads((root / 'capture.json').read_text())
h, w = config['height'], config['width']
prefix = root / name

def load(mode):
    file = root / (name + '-' + mode + '.raw')
    data = np.memmap(file, mode="r", dtype=np.uint8)
    g = data[:32*w*h].view(np.float16).reshape(4, h, w, 4)
    img = data[32*w*h:].reshape(h, w, 4)[:, :, :3]
    if config['format'].startswith('bgra'):
        img = img[:,:,::-1]
    Image.fromarray(img).save(root / (name + '-' + mode + '.png'))
    return g, img.astype(np.float32)

full, display = load('full')
neutral, gray = load('neutral')
direct, off = load('direct')
if not np.isfinite(full).all() or not np.isfinite(neutral).all() or not np.isfinite(direct).all():
    raise ValueError('Non-finite G-buffer')
pos = full[0].astype(np.float32)
x,y,z,obj = pos.transpose(2,0,1)
usable = (obj >= 2) & (full[2,:,:,3]>=0)
for alt in [neutral,direct]:
    usable &= (full[0] == alt[0]).all(axis=2) & (full[1,:,:,:2]==alt[1,:,:,:2]).all(axis=2)
# Unpack the folded octahedron to classify planar receivers by orientation.
a,b = full[1,:,:,:2].astype(np.float32).transpose(2,0,1)
nz = 1 - np.abs(a) - np.abs(b)
ny = np.where(nz<0,(1-np.abs(a))*np.where(b>=0,1,-1),b)
nx = np.where(nz<0,(1-np.abs(b))*np.where(a>=0,1,-1),a)
ny /= np.sqrt(np.maximum(.0001,nx*nx+ny*ny+nz*nz))
field = full[2,:,:,:3].astype(np.float32)
pigment = field-neutral[2,:,:,:3]
bounce = field-direct[2,:,:,:3]
def luma(rgb):
    return rgb[:,:,0]*.2126+rgb[:,:,1]*.7152+rgb[:,:,2]*.0722
energy = luma(field)
amount = luma(bounce)
color = np.ptp(pigment,axis=2)
def save(delta, key, gain, bias=0):
    image = np.where(usable[:,:,None], delta*gain+bias, bias)
    Image.fromarray(image.clip(0,255).astype(np.uint8)).save(root / (name+'-'+key+'.png'))
save(pigment, 'pigment', 512,128)
save(bounce, 'diffuse', 360)
save(display-gray, 'difference', 5,128)
floor = (obj==2)&(ny>.8)&(y< -1.23)
regions={'world':usable,'floor':floor,'wall':(obj==2)&(np.abs(ny)<.12),
         'bench':(obj==2)&(ny>.8)&(y> -1.13)&(y<.1),
         'props':obj>2}
if name in ('rear','torch','dark'):
    for i in range(4):
        regions['bay'+str(i+1)]=floor&(np.abs(x-(1.5-i)*1.32)<.48)&(z> -2.84)&(z< -2.45)
report={}
for label, region in regions.items():
    ok=usable & region
    count=int(ok.sum())
    if count<100:
        continue
    def avg(v):
        return np.round(v[ok].mean(axis=0,dtype=np.float64),5).tolist()
    def pct(v):
        return np.round(np.percentile(v[ok],[50,95]),5).tolist()
    report[label]=dict(n=count,meanLight=avg(energy),diffuse=avg(amount),pigment=pct(color),
                       rgb=avg(pigment),displayRGB=avg(display-gray),
                       displayChroma=pct(np.ptp(display-gray,axis=2)),
                       deltaDisplay=avg(luma(display-off)))
(root/(name+'.json')).write_text(json.dumps(report,indent=2))
print(name, {key:(value['diffuse'],value['pigment'][1],value['displayChroma'][1]) for key,value in report.items()})

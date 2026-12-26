"""Generate native-only texture sets from the user's original range atlas."""
from pathlib import Path
import numpy as np
import subprocess
from PIL import Image
import argparse
root=Path(__file__).resolve().parents[2]

def prepare(size):
    path=root/'.research'/('.nept-atlas-'+str(size))
    if not path.exists():
        subprocess.run(['node',str(root/'tools/range-atlas.mjs'),str(size)],check=True)
    data=np.memmap(path,mode='r',dtype='u1',shape=(size,size,9))
    target=root/'.research/range-quality'/('atlas-'+str(size))
    target.mkdir(exist_ok=True,parents=True)
    for i,key in enumerate(['color','orm','normal']):
        im=Image.fromarray(np.ascontiguousarray(data[...,3*i:3*i+3]))
        im.save(target/(key+'.jpg'),quality=96,subsampling=0)
        print(size,key,(target/(key+'.jpg')).stat().st_size,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('size',type=int,nargs='+',choices=[4096,8192])
    for size in parser.parse_args().size:
        prepare(size)

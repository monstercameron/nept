"""Pack per-vertex visibility for use in the NePT estimator."""
import argparse
from pathlib import Path
import json
import numpy as np

def pack(root,channels,output):
    info=json.loads((root/'skin.json').read_text())
    width=8192
    rows=(info['vertexCount']+width-1)//width
    dest=np.zeros((info['frames'],rows*width,channels),dtype='u1')
    dest[:,:,:]=255
    for i in info['used']:
        values=np.fromfile(root/f'{i}.rgba','u1').reshape(info['vertexCount'],4)
        dest[i,:len(values)]=values[:,-channels:]
    dest.tofile(output)
    print('width',width,'rows',rows,'channels',channels,'bytes',dest.nbytes)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('tag')
    cli.add_argument('--channels',type=int,choices=(1,4),default=1)
    cli.add_argument('--out',type=Path)
    opt=cli.parse_args()
    root=Path(__file__).resolve().parents[2]/'.research/range-quality'/opt.tag
    pack(root,opt.channels,opt.out or root/f'ao-{opt.channels}.bin')

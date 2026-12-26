"""Convert the user's local neon-3d range into a compact WebGPU mesh and animation stream."""
from pathlib import Path
import numpy as np
import struct,json,shutil,subprocess
from PIL import Image
base=Path(__file__).resolve().parents[1]
repo=base.parent.parent/'neon-3d'
src=repo/'assets'
out=base/'public'/'range'
out.mkdir(exist_ok=True)
tmp=base/'.research'/'.nept-atlas-4096'
if not tmp.exists(): subprocess.run(['node',str(base/'tools/range-atlas.mjs')],check=True)
atlas=np.fromfile(tmp,'u1').reshape(4096,4096,9)
for key,channels in [('color',[0,1,2]),('orm',[3,4,5]),('normal',[6,7,8])]:
    img=Image.fromarray(atlas[:,:,channels])
    img.save(out/(key+'.jpg'),quality=96,subsampling=0)
tmp.unlink()
sk=(src/'pistol.skl').read_bytes()
_,nj,nf,nv,nc,vm,_,_=struct.unpack_from('<8I',sk)
clips=[struct.unpack_from('<IIfI',sk,32+16*i)[:3] for i in range(nc)]
skin=np.frombuffer(sk,'u1',nv*8,32+nc*16).reshape(nv,8)
frames=np.frombuffer(sk,'<f4',nf*nj*12,32+nc*16+nv*8).reshape(nf,nj,3,4)
frames.tofile(out/'poses.bin')
ecs=(src/'pistol_range.ecs').read_bytes()
_,count,_,cloth=struct.unpack_from('<4I',ecs)
groups=[dict(kind=-1,pos=[0]*3),dict(kind=0,pos=[0]*3)]
colliders=[]
ids=np.ones(nv,np.uint32)
ids[:vm]=0
for i in range(count):
    e=struct.unpack_from('<4I24f',ecs,32+112*i)
    mask,flag,start,n=e[:4];kind=(mask>>10)&63
    if not n:
        colliders.append([*e[4:7],*e[20:23]])
    elif kind>=29 or e[5]<-3:
        ids[start:start+n]=999
    else:
        ids[start:start+n]=len(groups)
        groups.append(dict(kind=kind,pos=e[4:7],rot=e[8:12],half=e[20:23]))
pos=[];uv=[];tris=[]
for line in (src/'pistol_fps.obj').read_text().splitlines():
    if line.startswith('v '):pos.append(list(map(float,line.split()[1:])))
    if line.startswith('vt '):uv.append(list(map(float,line.split()[1:])))
    if line.startswith('f '):tris.append([int(k.split('/')[0])-1 for k in line.split()[1:]])
assert len(pos)==nv==len(uv)
# The banners are separate authored NeDO rest grids in the CLTH chunk.
_,banners,weights,_=struct.unpack_from('<4I',ecs,cloth)
cursor=cloth+16+weights
for k in range(banners):
    h=np.frombuffer(ecs,'<f4',256,cursor)
    grid=np.frombuffer(ecs,'<f4',384*4,cursor+1024).reshape(4,24,16)
    cursor+=1024+384*16
    for j in range(24):
        for i in range(16):
            x,y,z=grid[1:,j,i]
            a=len(pos)
            pos.append([h[4]+h[7]*x+h[8]*z,h[5]+y,h[6]+h[7]*z-h[8]*x])
            uv.append([h[29]+(h[30]-h[29])*i/15,h[31]+(h[32]-h[31])*j/23])
            if i and j:tris.extend([[a-17,a,a-16],[a-17,a-1,a]])
ids=np.pad(ids,(0,len(pos)-nv),constant_values=1)
pos=np.array(pos,'<f4');uv=np.array(uv,'<f4')
tris=np.array(tris,'<u4')
tris=tris[ids[tris[:,0]]!=999]
tris=tris[np.argsort(ids[tris[:,0]],kind='stable')]
assert (ids[tris]==ids[tris[:,0],None]).all()
normals=np.zeros_like(pos)
a,b,c=pos[tris].transpose(1,0,2)
face=np.cross(b-a,c-a)
face/=np.maximum(1e-9,np.linalg.norm(face,axis=1,keepdims=True))
for k in range(3):np.add.at(normals,tris[:,k],face)
normals/=np.maximum(1.e-9,np.linalg.norm(normals,axis=1,keepdims=True))
v=np.zeros((len(pos),12),'<f4')
v[:,:3]=pos;v[:,3]=ids;v[:,4:7]=normals;v[:,8:10]=uv
v[:vm,10:]=skin[:vm].view('<f4')
for i,g in enumerate(groups):
    rows=np.flatnonzero(ids[tris[:,0]]==i)
    g.update(first=int(rows[0])*3,count=len(rows)*3)
with (out/'mesh.bin').open('wb') as f:
    v.tofile(f); tris.tofile(f)
(out/'scene.json').write_text(json.dumps(dict(groups=groups,colliders=colliders,joints=nj,clips=clips,vertices=len(pos)),separators=(',',':')))
for name in ['gunshot','steel_ding','gong','hit_steel','glass_break','pot_break','hit_can','hit_card','hit_concrete','hit_wood','dry_fire','reload_mag_in','reload_mag_out','reload_rack','explosion','shell_ping',
             'hit_cloth','footstep','land_thud','slide_clack','chain','gas_jet']:
    shutil.copyfile(src/'audio'/(name+'.wav'),out/(name+'.wav'))
shutil.copyfile(repo/'LICENSE',out/'LICENSE')  # Keep the range-specific asset credits.
print(len(groups),len(tris),len(pos),banners,groups[2:4])
print('viewmodel bounds')
p=np.c_[pos[:vm],np.ones(vm)]
m=frames[0]
skinned=sum(np.einsum('nij,nj->ni',m[skin[:vm,i]],p)*skin[:vm,i+4:i+5]/255 for i in range(4))
print(skinned.min(0),skinned.max(0))

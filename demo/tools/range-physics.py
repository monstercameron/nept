"""Restore NECS rigid body, collider and cloth metadata beside the exported mesh."""
from pathlib import Path
import json,struct
root=Path(__file__).resolve().parents[1]
ecs=(root.parent.parent/'neon-3d/assets/pistol_range.ecs').read_bytes()
scene=json.loads((root/'public/range/scene.json').read_text())
_,count,_,cloth=struct.unpack_from('<4I',ecs)
bodies=[None,None]
surfaces=[]
for i in range(count):
    e=struct.unpack_from('<4I24f',ecs,32+i*112)
    mask,flag,start,n=e[:4]
    kind=(mask>>10)&63
    if not n:
        surfaces.append(e[25])
    elif kind<29 and e[5]>=-3:
        assert scene['groups'][len(bodies)]['kind']==kind
        bodies.append(dict(motion=flag,ghost=bool(mask&512),cylinder=bool(e[23]),
                           mass=e[24],friction=e[25],restitution=e[19],absorption=e[26],hardness=e[27]))
assert len(scene['groups'])==len(bodies) and len(scene['colliders'])==len(surfaces)
_,count,size,_=struct.unpack_from('<4I',ecs,cloth)
cursor=cloth+16+size
banners=[]
for i in range(count):
    h=struct.unpack_from('<256f',ecs,cursor)
    mass=struct.unpack_from('<384f',ecs,cursor+1024)
    banners.append(dict(header=h[:46],mass=mass))
    cursor+=1024+384*16
meta=dict(bodies=bodies,surfaces=surfaces,banners=banners,firstBanner=scene['vertices']-count*384)
(root/'src/range/physics-data.json').write_text(json.dumps(meta,separators=(',',':'),allow_nan=False))
print(len(bodies)-2,'rigid groups,',len(surfaces),'colliders,',count,'banners')

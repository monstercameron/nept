"""Build a Cornell-only teacher sequence. Keep all orbital frames out of training."""
import torch

from cornell import Cornell, ROOT
from moving_objects import make_lamp, pose, lamp_position, N
from selective import PathIndex, compile_index
from orbital_bench import reference, relative

OUT = ROOT / "predict_results"


def centers(s):
    f = s.factor
    i = torch.arange(s.p, device="cuda")
    axis = (s.geom.face[i//(f*f)] % 6)//2
    p = s.geom.pos[i//(f*f)].clone()
    p[i,(axis+1)%3] += ((i//f)%f + .5 - f*.5)/(9*f)
    p[i,(axis+2)%3] += (i%f + .5 - f*.5)/(9*f)
    return p


def proximity(p, balls):
    dist = (p[:,None,:]-balls[None,:,:3]).square().sum(2).sqrt()
    return (dist-balls[None,:,3]).amin(1).clamp_min(0)


@torch.no_grad()
def build():
    OUT.mkdir(exist_ok=True)
    s = Cornell(8,1024)
    s.setup()
    pos = centers(s)
    index = PathIndex(s, compile_index(), [0,1,2,3])
    lamp = make_lamp(s)
    x = reference(s,s.e)
    frames, distances, errors = [], [], []
    for i in range(2*N+1):
        s.balls.copy_(torch.tensor(pose(i/2,"all"),device="cuda"))
        index.update()
        e = lamp(lamp_position(i/2))
        for j in range(12):
            x = s.rho*s.transport(e+x)
        if i%24==0:
            errors.append(relative(x,reference(s,e)))
            print(i, errors[-1], flush=True)
        frames.append(x[0]/s.rho[0])
        distances.append(proximity(pos,s.balls))
    torch.save(dict(incoming=torch.stack(frames).cpu(),rho=s.rho[0].cpu(),
                    distance=torch.stack(distances).cpu(),check_pct=errors),OUT/"cornell.pt")


if __name__ == "__main__":
    build()

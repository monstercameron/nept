"""Matched Cornell-box object motion. CUDA Graphs, one warm update per frame."""
import argparse
import json
import math
import subprocess
from statistics import mean, median

import torch
from PIL import Image

from cornell import Cornell, SPHERES, BOXES, ROOT, check_geometry, display_rgb, clock, network
from temporal import solve

N=144
MODES=("static","silver","all")
OUT=ROOT/"moving_objects"


def pose(i,mode):
    """Prescribed grounded motion, one closed orbit over 144 frames."""
    if mode not in MODES:
        raise ValueError(mode)
    phase=2*math.pi*(i%N)/N
    a=math.sin(phase)
    b=math.sin(2*phase)
    c=.5-.5*math.cos(phase)
    offsets=[(.105*a,.073*b),(-.113*a,-.091*b),(.234*c,-.040*a),(.173*c,.096*a)]
    result=[]
    for j,(x,y,z,r) in enumerate(SPHERES):
        if mode=="all" or (mode=="silver" and j==2):
            dx,dz=offsets[j]
            x+=dx
            z+=dz
        result.append((x,y,z,r))
    check_geometry(result)
    for (x,y,z,r),(lo,hi) in zip(result,BOXES):
        assert lo[0]/9<x<hi[0]/9 and lo[2]/9<z<hi[2]/9
        assert abs(y-r-hi[1]/9)<1e-7
    return result


def lamp_position(i):
    j=i%48
    return .5*min(j,48-j)


def make_lamp(s):
    z=(s.geom.pos[:,2]*9).floor().repeat_interleave(64)
    z=z*8+(torch.arange(s.p,device="cuda")//8)%8
    ceiling=(s.geom.face==3).repeat_interleave(64)
    x=s.geom.pos[:,0].repeat_interleave(64)
    color=(ceiling & (x>1/3) & (x<2/3))[:,None]*s.scene[4]
    def at(pos):
        a=16+pos*.5
        return (color*((z+1-a).clamp(0,1)-(z+1-a-32).clamp(0,1))[:,None])[None]
    torch.testing.assert_close(at(0.),s.e)
    return at


def capture(s,model,lamp,spp,mode,initial,update_links=None,*,substeps=1,coefficients=None,
            camera=None,size=384,bgr=False,pose_fn=pose,patch_solver=None):
    pos=torch.zeros((),device="cuda")
    history=initial.clone()
    older=initial.clone() if coefficients is not None else None
    motion="static" if mode=="rebuild" else mode
    transforms=torch.tensor([pose_fn(i/substeps,motion) for i in range(N*substeps)],
                            device="cuda",dtype=torch.float32)
    def forward():
        s.scene[2,2].copy_(2/9+pos/144)
        if patch_solver is not None:
            patch_solver.refresh()
        elif mode!="static":
            (update_links or s.rebuild)()
        e=lamp(pos)
        if patch_solver is not None:
            x=patch_solver.correct(e,pos,history)
        elif coefficients is None:
            x=next(solve(s.transport,s.rho,e,model,1,history))
        else:
            from motion_model import update
            x=update(s.transport,s.rho,e,history,older,coefficients)
            older.copy_(history)
        history.copy_(x)
        image=(camera or s.render)(size,spp,x/s.rho)
        if hasattr(camera,"pack"):
            return camera.pack(image,bgr)
        rgb=display_rgb(image)
        return rgb.flip(-1) if bgr else rgb
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        forward()
        forward()
    torch.cuda.current_stream().wait_stream(stream)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output=forward()
    # The viewer consumes the previous frame while this one renders.
    # A reusable pair avoids pageable transfer staging for large images.
    buffers = ([torch.empty_like(output,device="cpu",pin_memory=True) for _ in range(2)]
               if hasattr(camera,"pack") else None)
    front=0
    def render(i):
        nonlocal front
        s.balls.copy_(transforms[i%(N*substeps)])
        pos.fill_(lamp_position(i/substeps))
        graph.replay()
        if buffers:
            front=1-front
            return buffers[front].copy_(output).numpy()
        return output.cpu().numpy()
    # Graph nodes contain raw device pointers. Retain closure-owned inputs
    # such as lamp coverage tensors for the entire lifetime of the graph.
    render.resources=(lamp,model,update_links,coefficients,camera,patch_solver)
    render.older=older
    render(0)
    history.copy_(initial)
    if patch_solver is not None:
        patch_solver.reset(initial)
    if older is not None:
        older.copy_(initial)
    return render,history


def encode(path,frames):
    # Encode the measured frames after timing. Playback rate is independent of FPS.
    subprocess.run(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24",
                    "-s:v","384x384","-framerate","30","-i","pipe:0","-an",
                    "-c:v","libx264","-preset","fast","-crf","13","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(path)],input=b"".join(frames),check=True)


@torch.no_grad()
def run(spp,selective=False):
    out=(OUT/"selective" if selective else OUT)/str(spp)
    out.mkdir(parents=True,exist_ok=True)
    if selective:
        from selective import PathIndex,compile_index
        kernels=compile_index()
    model=network()
    # Private hit tables avoid contaminating the static baseline with moving links.
    scenes={k:Cornell(8,1024) for k in MODES}
    jobs={}
    for key,s in scenes.items():
        s.setup()
        at=make_lamp(s)
        first=list(solve(s.transport,s.rho,s.e,model,6))[-1]
        update=None
        if selective and key!="static":
            moving=[2] if key=="silver" else [0,1,2,3]
            update=PathIndex(s,kernels,moving).update
        jobs[key]=(*capture(s,model,at,spp,key,first,update),at)
    clock()
    rows={k:[] for k in MODES}
    clips={k:[] for k in MODES}
    for i in range(1,N+1):
        # All six permutations recur equally often.
        shift=i%3
        order=MODES[shift:]+MODES[:shift]
        if i%2:
            order=order[::-1]
        for key in order:
            render,x,at=jobs[key]
            t=clock()
            image=render(i)
            elapsed=clock()-t
            rows[key].append(dict(frame=i,ms=elapsed))
            clips[key].append(image.tobytes())
        if i%12==0 or i==1:
            for key,s in scenes.items():
                _,x,at=jobs[key]
                e=at(lamp_position(i))
                assert s.missed.item()<s.p*s.spp*1e-5
                # Compare recorded graph results to fresh geometry and an eager solve.
                expected=torch.tensor(pose(i,key),device="cuda",dtype=torch.float32)
                torch.testing.assert_close(s.balls,expected)
                probe=display_rgb(s.render(384,spp,x/s.rho)).cpu().numpy()
                assert probe.tobytes()==clips[key][-1]
                if key!="static":
                    before=s.transport(x+e)
                    s.rebuild()
                    torch.testing.assert_close(before,s.transport(x+e),rtol=0,atol=0)
                ref=list(solve(s.transport,s.rho,e,model,24))[-1]
                assert (s.rho*s.transport(ref+e)-ref).abs().max()<2e-6
                err=100*((x-ref).norm()/ref.norm()).item()
                rows[key][-1]["patch_error_pct"]=err
                if i in (1,36,72,108,144):
                    Image.frombytes("RGB",(384,384),clips[key][-1]).save(out/f"{key}_{i}.png")
            if i%48==0:
                print(spp,i,{k:round(mean(r["ms"] for r in v),2) for k,v in rows.items()},flush=True)
    summary={}
    for key,v in rows.items():
        times=[r["ms"] for r in v]
        errors=[r["patch_error_pct"] for r in v if "patch_error_pct" in r]
        summary[key]=dict(fps=1000/mean(times),mean_ms=mean(times),median_ms=median(times),
            p95_ms=sorted(times)[136],within_budget=sum(t<=1000/60 for t in times),
            mean_error=mean(errors),max_error=max(errors))
    print(summary,flush=True)
    (out/"run.json").write_text(json.dumps(dict(spp=spp,n=N,summary=summary,frames=rows),
                                            indent=2,allow_nan=False))
    for key in MODES:
        encode(out/f"{key}.mp4",clips[key])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--spp",type=int,choices=(32,128),default=128)
    parser.add_argument("--selective",action="store_true",
                        help="Use spatially indexed path updates on moving frames")
    args=parser.parse_args()
    run(args.spp,args.selective)

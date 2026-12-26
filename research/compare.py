"""Compare the archived NePT images with continuous-space diffuse camera paths."""
import json
from pathlib import Path
import shutil

import torch
from PIL import Image, ImageChops
from rooms import Room

SIZE = 384
BATCH = 8
DEPTH = 40
ROOT = Path(__file__).resolve().parent


def render(kernel, split, seed):
    out = ROOT/"comparison"/split
    out.mkdir(parents=True, exist_ok=True)
    archived = ROOT/"runs/2026-12-25-001"/split
    shutil.copyfile(archived/"nept_4.png", out/"nept.png")
    r = Room(9, seed, "cuda")
    rho, emission = r.material(seed+1000, bright=True)
    lamp = r.pos[emission[:, 0] > 0]
    low = lamp.amin(0) - torch.tensor([.5, 0., .5], device="cuda")/r.n
    span = 2*(lamp.mean(0)-low)
    eye = torch.tensor([.5, .56, -1.05], device="cuda")
    scene = torch.stack([r.lo, r.hi, low, span, emission.amax(0), eye])
    palette = torch.zeros(12, 3, device="cuda")
    palette[r.face] = rho
    axis = (torch.arange(SIZE, device="cuda")+.5)/SIZE
    y, x = torch.meshgrid(1-axis, axis, indexing="ij")
    camera = torch.stack([x, y, torch.full_like(x, 1e-6)], -1)
    samples = torch.empty(BATCH, SIZE, SIZE, 3, device="cuda")
    first = torch.empty(SIZE, SIZE, dtype=torch.int32, device="cuda")
    accum = torch.zeros_like(camera)
    assert samples.numel()//3 % 256 == 0
    for offset in range(0, 2048, BATCH):
        kernel(grid=(samples.numel()//3//256, 1, 1), block=(256, 1, 1),
               args=[camera, scene, palette, samples, first, SIZE*SIZE, offset, DEPTH])
        if offset == 0:
            mismatches = (first != r.face[r.camera(SIZE)]).sum().item()
            print(split, "surface mismatches", mismatches, flush=True)
            assert mismatches == 0
        accum += samples.sum(0)
        count = offset + BATCH
        if count in (8, 64, 512, 2048):
            im = accum/count
            if not torch.isfinite(im).all() or im.min() < 0:
                raise ValueError((torch.isfinite(im).logical_not().sum(), im.amin(), im.amax()))
            display = ((im/(1+im))**(1/2.2)*255).round().byte().cpu().numpy()
            Image.fromarray(display).save(out/f"pt_{count}.png")
            print(split, count, "spp", im.mean((0, 1)).tolist(), flush=True)
        elif count % 64 == 0:
            torch.cuda.synchronize()
    a = Image.open(out/"pt_2048.png")
    b = Image.open(out/"nept.png")
    ImageChops.difference(a, b).point(lambda v: min(v*10,255)).save(out/"difference.png")
    side = Image.new("RGB", (SIZE*2, SIZE))
    side.paste(a)
    side.paste(b, (SIZE,0))
    side.save(out/"side_by_side.png")
    (out/"settings.json").write_text(json.dumps(dict(geometry=seed, material=seed+1000,
        resolution=SIZE, depth=DEPTH, samples=[8,64,512,2048], mismatches=mismatches,
        left="Classic path tracing 2048 spp", right="Archived NePT 4 steps",
        difference="Absolute difference in 8-bit display RGB times 10"), indent=2))


if __name__ == "__main__":
    kernel = torch.cuda._compile_kernel((ROOT/"classic.cu").read_text(), "trace_paths")
    render(kernel, "results", 10138)
    render(kernel, "validation", 80722)

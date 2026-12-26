"""Allocate camera work by reflection coverage for the fixed Cornell eye."""
import torch
from cornell import ROOT, launch


def compile_view():
    sources = ["classic.cu", "refine.cu", "cornell.cu", "cornell_view.cu", "adaptive.cu"]
    code = "#define BOX_COUNT 2\n" + "\n".join((ROOT / f).read_text() for f in sources)
    return torch.cuda._compile_kernel(code, "adaptive_view")


def camera(scene, kernel, flat_samples=32):
    def render(size, spp, cache):
        assert 0 < flat_samples <= spp <= len(scene.sequence)
        out = torch.empty(size, size, 3, device="cuda")
        launch(kernel, (size*size+7)//8, scene.scene, scene.balls, scene.geom.lut,
               cache, out, scene.sequence, scene.factor, size, flat_samples, spp)
        return out
    return render

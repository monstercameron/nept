"""Allocate camera work by reflection coverage for the fixed Cornell eye."""
import torch
from cornell import ROOT, launch

FULL_HD = (1920, 1080)


def dimensions(size):
    w, h = (size, size) if isinstance(size, int) else size
    if min(w,h) < 1 or (w != h and 9*w != 16*h):
        raise ValueError("Expected a square or 16:9 frame")
    return w, h


def compile_view():
    sources = ["classic.cu", "refine.cu", "cornell.cu", "cornell_view.cu", "adaptive.cu"]
    code = "#define BOX_COUNT 2\n" + "\n".join((ROOT / f).read_text() for f in sources)
    return torch.cuda._compile_kernel(code, "adaptive_view")


def camera(scene, kernel, flat_samples=32):
    def render(size, spp, cache):
        assert 0 < flat_samples <= spp <= len(scene.sequence)
        width, height = dimensions(size)
        out = torch.empty(height, width, 3, device="cuda")
        launch(kernel, (width*height+7)//8, scene.scene, scene.balls, scene.geom.lut,
               cache, out, scene.sequence, scene.factor, width, height, flat_samples, spp)
        return out
    return render

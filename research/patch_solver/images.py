"""Side-by-side frames of the doorway: path-traced, converged patches, methods."""
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw

import scenes as sc
from bench import path_traced, positions
from heldout import Case
from runtime import GATHERS, METHODS, Runtime
from temporal import predict

ARMS = ("exact3b_4", "netb_4", "cells_1", "cells_2")


@torch.no_grad()
def run(seed, grid, frames=(25, 49), speed=2.):
    case = Case("doorway", seed, grid//9, coarse=("parent",))
    r = Runtime(case, nets=("net",))
    view = case.view.long()
    path = positions(round(case.scene.scene[2, 2].item()*9), speed)
    refs, x = [], None
    for at in path[:max(frames)+1]:
        x = case.converge(case.lamp(at), x)
        refs.append(x)
    shown = {i: [] for i in frames}
    for i in frames:
        e = case.lamp(path[i])
        pt, _ = path_traced(case, seed, "doorway", path[i], i, speed)
        shown[i] += [("Path traced, 8,192 paths", pt), ("Converged patches", sc.res.display((refs[i]+e)[0, view]).astype(float))]
    for name in ARMS:
        last = older = refs[0]
        for i, at in enumerate(path[1:max(frames)+1], 1):
            e = case.lamp(at).contiguous()
            older = last if i == 49 else older
            y = r.frame(e, predict(last, older, "predict").contiguous(), METHODS[name]).clone()
            older, last = last, y
            if i in frames:
                shown[i].append((f"{name}, {GATHERS[name]} full gather(s)", sc.res.display((y+e)[0, view]).astype(float)))
    rows = []
    for i in frames:
        base = shown[i][1][1]
        top, low = [], []
        for title, im in shown[i]:
            diff = np.clip(np.abs(im-base)*8, 0, 255)
            for strip, a, text in ((top, im, f"Frame {i}. {title}"), (low, diff, "8x difference from converged")):
                p = Image.fromarray(a.astype(np.uint8))
                ImageDraw.Draw(p).text((6, 6), text, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
                strip.append(np.asarray(p))
        rows += [np.concatenate(top, 1), np.concatenate(low, 1)]
    Image.fromarray(np.concatenate(rows, 0)).save(sc.HERE/"results"/f"doorway_{seed}_{grid}.png")


if __name__ == "__main__":
    sc.res.initialize()
    run(int(sys.argv[1]), int(sys.argv[2]))

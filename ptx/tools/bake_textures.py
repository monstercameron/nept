"""Decode the material atlases and store six box-filtered mip levels each."""
import os, sys
import numpy as np
from PIL import Image
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "..", "demo", "public", "range")
OUT = os.path.join(ROOT, "build", "tex")


def chain(path, srgb, levels=6):
    cur = np.array(Image.open(path).convert("RGBA"), np.uint8)
    size = cur.shape[1], cur.shape[0]
    i = np.arange(256) / 255
    lut = np.where(i <= .04045, i / 12.92, ((i + .055) / 1.055) ** 2.4).astype(np.float32)
    out = [cur.tobytes()]
    for _ in range(1, levels):
        f = cur.astype(np.float32) / 255
        if srgb:
            f[..., :3] = lut[cur[..., :3]]
        f = .25 * (f[0::2, 0::2] + f[0::2, 1::2] + f[1::2, 0::2] + f[1::2, 1::2])
        if srgb:
            c = f[..., :3]
            f[..., :3] = np.where(c <= .0031308, c * 12.92, 1.055 * np.maximum(c, 1e-9) ** (1 / 2.4) - .055)
        # Requantize per level, as the render-target mip chain does.
        cur = np.round(np.clip(f, 0, 1) * 255).astype(np.uint8)
        out.append(cur.tobytes())
    return size, b"".join(out)


os.makedirs(OUT, exist_ok=True)
for name, srgb in (("color", True), ("orm", False), ("normal", False), ("panels", True)):
    size, blob = chain(os.path.join(SRC, name + ".jpg"), srgb)
    open(os.path.join(OUT, name + ".bin"), "wb").write(blob)
    print(name, size, len(blob))

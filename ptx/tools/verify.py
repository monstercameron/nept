"""Replay one captured frame through the PTX kernels and compare with WebGPU.

    python tools/verify.py 6 [222 280 ...]

Loads the WebGPU state after frame F-1, applies the CPU writes of frame F,
runs the PTX passes in the recorded order and compares every buffer and
render target with the WebGPU state after frame F.
"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from cudart import Cuda, pack

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CAP, OUT = os.path.join(ROOT, "build", "cap"), os.path.join(ROOT, "build", "ptx")
layout = json.load(open(os.path.join(CAP, "layout.json")))
W, H = layout["width"], layout["height"]
CLOTH = {"cs_predict", "cs_energy_and_reduce", "cs_nedo_gradient_scale", "cs_nedo_encode", "cs_nedo_graph_update",
         "cs_nedo_scale_and_apply", "cs_red", "cs_black", "cs_advance", "cs_finalize_normals"}
MAIN = dict(objects=30, bones=33, mesh=8, faces=11, nodes=12, bounds=13, observations=14, bounce=15, adjacent=16,
            resolved=15, swept=31, lastObjects=32, bannerHistory=22, effects=34, returnsOut=35, returnsIn=35,
            movingOut=36, movingIn=36, newLinks=37, links=37, newIndirect=38, incoming=38, previousIndirect=39,
            historyOut=39, indices=9)
FABRIC = dict(mesh_topo=17, mesh_geom=18, weights=19, state_vec=20, act_fp16=23, aux_f32=21, pool_i32=24, render_verts=22, jobs=25, vertices=8, faces=11)
PUBLISH = dict(cloth=22, jobs=25, vertices=8, faces=11)
STRIDE = dict(mesh=48, bounds=32, objects=80, bounds_=32, cloth=80, jobs=4)
NAMES = {8: "vertices", 11: "faces", 14: "observations", 15: "resolved", 20: "cloth state", 21: "cloth aux",
         22: "cloth verts", 24: "pool", 35: "returns", 36: "moving", 37: "links", 38: "indirect", 39: "last indirect"}
TARGETS = {5: "beam depth", 6: "pulse depth", 13: "rays", 14: "reflect0", 15: "reflect1", 16: "scene", 18: "glow", 19: "display",
           20: "history0", 21: "history1", 0: "output", 8: "position0", 9: "position1", 10: "normal", 11: "base", 12: "irradiance"}


# The three textureSampleBias calls of the material shader (coverageSamples = 2).
BIAS = dict(albedo=-.72, orm=-.5, bump=-.25)


COMPRESS = int(os.environ.get("COMPRESS", "1"))


class Renderer:
    def __init__(self, cuda=None, kernels="kernels.json", folder=OUT):
        self.cu = cu = cuda or Cuda()
        self.folder = folder
        self.meta = json.load(open(os.path.join(folder, kernels)))
        self.fn = {}
        for k in self.meta:
            self.fn[k] = cu.function(cu.module(os.path.join(folder, k + ".cubin")), k)
        self.buf, self.size, self.host = {}, {}, {}
        for i, b in enumerate(layout["buffers"]):
            if i in layout["dead"]:
                continue
            self.buf[i], self.size[i] = cu.alloc(b["size"]), b["size"]
            if i in (10, 26, 27, 28, 29):
                self.host[i] = bytearray(b["size"])
        self.tex, self.tsize = {}, {}
        for i, t in enumerate(layout["textures"]):
            if t["mips"] > 1:
                continue
            w, h = t["size"][:2]
            px = 8 if t["format"] == "rgba16float" else 4
            self.tex[i], self.tsize[i] = (cu.alloc_compressible if COMPRESS else cu.alloc)(w * h * px), (w, h, px)
        self.samplers = {i: cu.linear_texture(self.tex[i], *self.tsize[i][:2]) for i in (16, 18, 19, 20, 21)}
        self.maps = {}
        for name, key, w, h, srgb in (("albedo", "color", 4096, 4096, 1), ("orm", "orm", 4096, 4096, 0),
                                      ("bump", "normal", 4096, 4096, 0), ("prints", "panels", 3200, 1568, 1)):
            self.maps[name], array = cu.mip_texture(
                np.fromfile(os.path.join(ROOT, "build", "tex", key + ".bin"), np.uint8), w, h, srgb)
            if name in BIAS:
                self.maps[name + "_bias"] = cu.mip_view(array, srgb, bias=BIAS[name])
        self.stream = np.memmap(os.path.join(CAP, "stream.bin"), np.uint8, "r")
        self.cloth_slot = 0

    # -- state -----------------------------------------------------------
    def load_state(self, frame):
        d = os.path.join(CAP, "state", str(frame))
        for i in self.buf:
            p = os.path.join(d, f"b{i}.bin")
            if os.path.exists(p):
                a = np.fromfile(p, np.uint8)
                self.cu.put(self.buf[i], a)
                if i in self.host:
                    self.host[i][:] = a.tobytes()
        for i in self.tex:
            p = os.path.join(d, f"t{i}.bin")
            if os.path.exists(p):
                self.cu.put(self.tex[i], np.fromfile(p, np.uint8))

    def load_init(self):
        for i in self.buf:
            p = os.path.join(CAP, "init", f"{i}.bin")
            if os.path.exists(p):
                a = np.fromfile(p, np.uint8)
                self.cu.put(self.buf[i], a)
                if i in self.host:
                    self.host[i][:len(a)] = a.tobytes()

    def writes(self, frame):
        for i, off, n, at in layout["frames"][frame]["writes"]:
            data = self.stream[at:at + n]
            if i in self.host:
                self.host[i][off:off + n] = data.tobytes()
            else:
                self.cu.put(self.buf[i], np.ascontiguousarray(data), off)
        self.uniform = bytes(self.host[10])
        self.step = struct.unpack_from("<I", self.uniform, 336)[0]

    # -- binding ---------------------------------------------------------
    def images(self):
        i = self.step % 2
        return dict(positionMap=8 + i, normalMap=10, baseMap=11, scene=16, glow=18, viewDepth=17, irradianceMap=12, rayMap=13,
                    lastReflection=15 - i, lastPosition=9 - i, reflections=14 + i, displayNow=19, displayLast=21 - i,
                    stableImage=20 + i, beamRead=5, beamWrite=5, impulseRead=6, impulseWrite=6, gunDepth=7)

    OUTPUT = dict(trace="rayMap", reconstruct="reflections", composite="scene", bloom="glow", finish="displayNow",
                  learnedTemporal="stableImage")

    def values(self, entry, extra=None):
        im = self.images()
        table = FABRIC if entry in CLOTH or entry.startswith("panel") else PUBLISH if entry == "publish" else MAIN
        v = {}
        for n, size, kind in self.meta[entry]["params"]:
            if extra and n in extra:
                v[n] = extra[n]
            elif kind == "uniform":
                v[n] = bytes(self.host[26 + self.cloth_slot]) if n == "params" else self.uniform
            elif kind == "buffer":
                v[n] = self.buf[table[n]]
            elif kind == "length":
                v[n] = self.size[table[n[:-2]]] // STRIDE[n[:-2]]
            elif n in ("out", "out_w", "out_h"):
                k = 0 if entry == "shutterPresent" else im[self.OUTPUT[entry]]
                v[n] = self.tex[k] if n == "out" else self.tsize[k][n == "out_h"]
            elif kind == "texture":
                v[n] = self.maps.get(n[:-2]) or self.samplers[im[n[:-2]]]
            elif kind == "image":
                v[n] = self.tex[im[n]]
            elif kind in ("width", "height"):
                v[n] = self.tsize[im[n[:-2]]][kind == "height"]
            else:
                raise KeyError(n)
        return v

    def run(self, entry, grid, extra=None):
        m = self.meta[entry]
        self.cu.launch(self.fn[entry], grid, m["block"], pack(m["params"], self.values(entry, extra)))

    def pixel_grid(self, entry):
        v = self.values(entry)
        return (-(-v["out_w"] // 16), -(-v["out_h"] // 8), 1)

    def geometry(self, frame):
        """Stand-in until the rasterizer runs: use the WebGPU G-buffer."""
        d = os.path.join(CAP, "state", str(frame))
        for i in (8 + self.step % 2, 10, 11, 12):
            self.cu.put(self.tex[i], np.fromfile(os.path.join(d, f"t{i}.bin"), np.uint8))

    def frame(self, frame, inject=()):
        """inject: passes whose WebGPU output replaces ours."""
        self.writes(frame)
        self.cloth_slot = 0
        done = False
        for p in layout["frames"][frame]["passes"]:
            entry, *a = p
            if entry == "geometry":
                if not done:
                    self.geometry(frame)
                done = True
            elif entry in ("gunShadow", "transientColor"):
                continue
            elif entry not in self.fn:
                print("missing", entry)
            elif entry in self.OUTPUT or entry == "shutterPresent":
                self.run(entry, self.pixel_grid(entry))
                if entry in inject:
                    k = self.images()[self.OUTPUT[entry]]
                    self.cu.put(self.tex[k], np.fromfile(os.path.join(CAP, "state", str(frame), f"t{k}.bin"), np.uint8))
            else:
                self.run(entry, (list(a) + [1, 1])[:3])
                if entry == "cs_advance":
                    self.cloth_slot += 1
        self.cu.sync()


def as_float(raw, fmt):
    if fmt == "half":
        return raw.view(np.float16).astype(np.float32)
    if fmt == "u8":
        return raw.astype(np.float32)
    return raw.view(np.float32)


def compare(r, frame):
    d = os.path.join(CAP, "state", str(frame))
    rows = []
    for table, names, prefix in ((r.buf, NAMES, "b"), (r.tex, TARGETS, "t")):
        for i, label in names.items():
            path = os.path.join(d, f"{prefix}{i}.bin")
            if not os.path.exists(path):
                continue
            want = np.fromfile(path, np.uint8)
            got = r.cu.get(table[i], len(want), np.uint8)
            same = np.mean(want.view(np.uint32) == got.view(np.uint32))
            fmt = "raw" if prefix == "b" else "half" if r.tsize[i][2] == 8 else "u8" if i == 0 else "raw"
            if i in (37, 24) and prefix == "b":
                rows.append((label, same, float("nan"), float("nan"), float("nan")))
                continue
            a, b = as_float(want, fmt), as_float(got, fmt)
            if i == 14 and prefix == "b":  # packed half pair in the slope lane
                a, b = np.delete(a.reshape(-1, 16), 7, 1), np.delete(b.reshape(-1, 16), 7, 1)
            ok = np.isfinite(a) & np.isfinite(b)
            e = np.abs(a - b)[ok]
            scale = float(np.sqrt(np.mean(a[ok].astype(np.float64) ** 2))) or 1
            rows.append((label, same, float(e.max()) if e.size else 0, float(np.sqrt(np.mean(e.astype(np.float64) ** 2))) / scale, float(np.mean(~ok))))
    print(f"frame {frame}")
    print(f"  {'':16s}{'identical':>10s}{'max abs':>12s}{'rel rms':>12s}{'non-finite':>11s}")
    for n, s, m, e, bad in rows:
        print(f"  {n:16s}{100 * s:9.3f}%{m:12.4g}{e:12.3g}{bad:11.2g}")
    return rows


if __name__ == "__main__":
    r = Renderer()
    for f in map(int, sys.argv[1:] or ["6"]):
        r.load_state(f - 1)
        r.frame(f)
        compare(r, f)

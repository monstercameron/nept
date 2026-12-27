"""The renderer with RT-core traversal and PTX primary visibility.

    python tools/rays.py 6 222 280 714 1501 3072

Same comparison as verify.py, with no WebGPU geometry injected.
"""
import json, os, struct, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from verify import *
from optixrt import Optix, UPDATE, COMPACT, FAST_TRACE, FAST_BUILD

# Small moving meshes: fast builds refit in under half the time and trace alike.
MOVING = FAST_BUILD | UPDATE
REBUILD = 16  # frames between full instance rebuilds
from cudart import cuMemcpyDtoD

BANNER_FIRST, BANNER_COUNT = 97264, 2688
LAUNCH = 1536


class RayRenderer(Renderer):
    def __init__(self, **kw):
        super().__init__(**kw)
        cu = self.cu
        self.rt = Optix(cu)
        info = json.load(open(os.path.join(self.folder, "rays.json")))
        self.offsets, self.kinds, self.programs = info["offsets"], info["kinds"], info["programs"]
        texts = {k: open(os.path.join(self.folder, f"rt_{k}.ptx")).read() for k in self.programs}
        self.rays = {}
        for k in self.programs:
            self.rays.update(self.rt.pipeline({k: texts[k]}, LAUNCH, 3 if "weaponBvh" in texts[k] or k in ("primary", "gunMap") else 2))
        self.block = cu.alloc(LAUNCH)
        self.scene()

    def scene(self):
        cu = self.cu
        v = np.fromfile(os.path.join(CAP, "init", "8.bin"), np.float32).reshape(-1, 12)
        tri = np.fromfile(os.path.join(CAP, "init", "9.bin"), np.uint32)[:585987].reshape(-1, 3)
        cu.put(self.buf[8], v)
        obj = v[tri[:, 0], 3].astype(int)
        cloth = (tri[:, 0] >= BANNER_FIRST) & (tri[:, 0] < BANNER_FIRST + BANNER_COUNT)
        group = np.where(cloth, 1000, obj)  # cloth last
        order = np.argsort(group, kind="stable")
        tri, group = tri[order], group[order]
        self.corners = cu.alloc(tri.nbytes)
        cu.put(self.corners, tri)
        self.triangles = len(tri)
        self.accels = {}
        rows = []
        for g in np.unique(group):
            at = np.flatnonzero(group == g)
            first, count = int(at[0]), len(at)
            if g == 0:
                self.weapon = (first, count)
                rows.append([0, first, 0, 0])  # handle follows with the first skinned pose
                continue
            flags = MOVING if g == 1000 else FAST_TRACE | COMPACT
            a = self.rt.build(self.rt.triangles(self.buf[8], len(v), 48, self.corners + 12 * first, count), flags)
            self.accels[int(g)] = a
            rows.append((1 if g == 1000 else int(g), first, a.handle.value & 0xffffffff, a.handle.value >> 32))
        self.skinned = cu.alloc(16 * len(v))
        self.raster = cu.alloc(64 * len(v))
        self.vis = cu.alloc(4 * W * H * 2)
        self.info, self.info_rows = cu.alloc(16 * len(rows)), np.array(rows, np.uint32)
        cu.put(self.info, self.info_rows)
        self.rows = len(rows)
        self.quads = cu.alloc(80 * 416)
        self.bins = cu.alloc(4 * 13 * (W // 16) * ((H + 7) // 8))
        self.effect_count = 0
        self.inst = cu.alloc(80 * len(rows))
        self.host[10][:] = open(os.path.join(CAP, "init", "10.bin"), "rb").read().ljust(len(self.host[10]), b"\0") \
            if os.path.exists(os.path.join(CAP, "init", "10.bin")) else self.host[10]
        self.ias = self.gas = None

    EXTRA = dict(corners="corners", raster="raster", rasterOut="raster", vis="vis", visOut="vis", skinnedOut="skinned",
                 instanceInfo="info", instancesOut="inst", quads="quads", quadsOut="quads", bins="bins", binsOut="bins")

    def extra(self):
        i = 8 + self.step % 2
        out = {k: getattr(self, v) for k, v in self.EXTRA.items()}
        out.update(outPosition=self.tex[i], outNormal=self.tex[10], outBase=self.tex[11], outIrradiance=self.tex[12],
                   outDepth=self.tex[17], instanceInfo_n=self.rows, mesh_n=self.size[8] // 48,
                   quads_n=self.effect_count, sceneLayer=self.tex[16], sceneLayer_w=W, sceneLayer_h=2 * H,
                   outGun=self.tex[7], outGun_w=256, outGun_h=256)
        for k in ("Position", "Normal", "Base", "Irradiance", "Depth"):
            out[f"out{k}_w"], out[f"out{k}_h"] = W, 2 * H
        return out

    def run(self, entry, grid, extra=None):
        super().run(entry, grid, {**self.extra(), **(extra or {})})

    def structures(self):
        """Acceleration structures for this frame's vertices and transforms."""
        rt = self.rt
        n = self.size[8] // 48
        self.run("skin", (491 + 14, 1, 1))
        if self.ias is None:
            first, count = self.weapon
            self.gas = rt.build(rt.triangles(self.skinned, n, 16, self.corners + 12 * first, count), MOVING)
            h = self.gas.handle.value
            self.info_rows[self.info_rows[:, 0] == 0, 2:] = h & 0xffffffff, h >> 32
            self.cu.put(self.info, self.info_rows)
            rt.rebuild(self.accels[1000], True)
            self.run("instances", (-(-self.rows // 64), 1, 1))
            self.ias, self.age = rt.build(rt.instances(self.inst, self.rows), FAST_TRACE | UPDATE), 0
        else:
            rt.rebuild(self.gas, True)
            rt.rebuild(self.accels[1000], True)
            self.run("instances", (-(-self.rows // 64), 1, 1))
            self.age += 1
            rt.rebuild(self.ias, self.age % REBUILD != 0)

    def ray_block(self):
        """One launch block serves every ray program."""
        im, block = self.images(), bytearray(LAUNCH)
        block[:672] = self.uniform
        extra = {**self.extra(), "sceneBvh": self.ias.handle.value, "weaponBvh": self.gas.handle.value,
                 "out": self.tex[13], "out_w": W // 2}
        for n, off in self.offsets.items():
            size, kind = self.kinds[n]
            if n in extra:
                v = extra[n]
            elif kind == "buffer":
                v = self.buf[MAIN[n]]
            elif kind == "length":
                v = self.size[MAIN[n[:-2]]] // STRIDE[n[:-2]]
            elif kind == "texture":
                v = self.maps.get(n[:-2]) or self.samplers[im[n[:-2]]]
            elif kind == "image":
                v = self.tex[im[n]]
            else:
                v = self.tsize[im[n[:-2]]][kind == "height"]
            struct.pack_into("<Q" if size == 8 else "<I", block, off, v)
        self.cu.put(self.block, bytes(block))

    def shoot(self, name, w, h=1, d=1):
        self.rt.launch(self.rays[name], self.block, LAUNCH, w, h, d)

    def geometry(self, frame):
        n = self.size[8] // 48
        self.run("transform", (-(-n // 64), 1, 1))
        self.shoot("primary", W, 2 * H)
        self.run("shade", (W // 16, 2 * H // 8, 1))

    def frame(self, frame, inject=()):
        self.writes(frame)
        self.cloth_slot = self.effect_count = 0
        done = ready = False
        for p in layout["frames"][frame]["passes"]:
            entry, *a = p
            if not (entry in CLOTH or entry == "publish") and not ready:
                self.structures()
                self.ray_block()
                ready = True
            grid = (list(a) + [1, 1])[:3]
            if entry == "geometry":
                if not done:
                    self.geometry(frame)
                done = True
            elif entry == "gunShadow":
                if a[0] > 2000:
                    self.shoot("gunMap", 256, 256)
            elif entry == "transientColor":
                if self.effect_count == 0:
                    self.effect_count = a[1]
                    self.shoot("effectSetup", a[1])
                    self.run("effectBins", (-(-(W // 16) * ((H + 7) // 8) // 64), 1, 1))
                    self.run("effectBlend", (W // 16, 2 * H // 8, 1))
            elif entry == "trace":
                self.shoot("trace", W // 2, H // 2)
            elif entry in self.rays:
                self.shoot(entry, *(g * b for g, b in zip(grid, self.meta[entry]["block"])))
            elif entry in self.OUTPUT or entry == "shutterPresent":
                self.run(entry, self.pixel_grid(entry))
            else:
                self.run(entry, grid)
                if entry == "cs_advance":
                    self.cloth_slot += 1
        self.cu.sync()


if __name__ == "__main__":
    r = RayRenderer()
    for f in map(int, sys.argv[1:] or ["6"]):
        r.load_state(f - 1)
        r.frame(f)
        compare(r, f)

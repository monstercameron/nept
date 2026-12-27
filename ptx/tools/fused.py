"""The fused frame: packed buffers, both sample layers lit in one kernel.

    python tools/fused.py 6 222 280 714 1501 3072          image comparison
    python tools/fused.py time 6 222 280 714 1501 3072     GPU ms per pass
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from rays import *

GEOMETRY = {"geometry", "trace", "reconstruct", "composite", "bloom", "finish", "learnedTemporal", "shutterPresent", "transientColor"}
OTHER = CLOTH | {"publish"}


class FusedRenderer(RayRenderer):
    def __init__(self, **kw):
        super().__init__(**kw)
        cu, n = self.cu, W * H
        take = cu.alloc_compressible if COMPRESS else cu.alloc
        self.surfs = [take(8 * n), take(8 * n)]
        self.normals, self.motions, self.coats = take(4 * n), take(4 * n), take(4 * n)
        self.paint, self.lights = take(8 * n), take(8 * n)
        self.halo_size = (W // 2, H // 2)
        self.halo = cu.alloc(8 * self.halo_size[0] * self.halo_size[1])
        self.halo_t = cu.linear_texture(self.halo, *self.halo_size)
        self.paces = cu.alloc(64 * (W // 16) * ((H + 7) // 8))
        self.settle, self.everyone = 0, 1

    def extra(self):
        i = self.step % 2
        out = super().extra()
        out.update(surf=self.surfs[i], surfOut=self.surfs[i], surfLast=self.surfs[1 - i], normals=self.normals, normalsOut=self.normals,
                   motions=self.motions, motionOut=self.motions, coats=self.coats, coatsOut=self.coats, paint=self.paint,
                   paintOut=self.paint, lights=self.lights, lightOut=self.lights, reflectionOut=self.tex[14 + i],
                   reflectionOut_w=W, glowOut=self.tex[18], stableOut=self.tex[20 + i], stableOut_w=W, haloOut=self.halo,
                   haloMap_t=self.halo_t, everyone_n=self.everyone, paces=self.paces, paceOut=self.paces, screenOut=self.tex[0])
        out["glowOut_w"], out["glowOut_h"] = self.tsize[18][:2]
        out["haloOut_w"], out["haloOut_h"] = self.halo_size
        return out

    def load_state(self, frame):
        """Rebuild last frame's packed depth from the captured positions."""
        super().load_state(frame)
        u = np.frombuffer(bytes(self.host[10]), np.float32)
        step = struct.unpack_from("<I", self.host[10], 336)[0]
        p = self.cu.get(self.tex[8 + step % 2], W * H * 2 * 8, np.float16).reshape(-1, 4).astype(np.float32)
        d = np.maximum((p[:, :3] - u[64:67]) @ u[24:27], .03).astype(np.float32)
        w = np.where(p[:, 3] == 0, 0, (d.view(np.uint32) & 0xffffff80) | p[:, 3].astype(np.uint32)).astype(np.uint32)
        self.cu.put(self.surfs[step % 2], w)
        self.settle = int(self.cu.get(self.buf[39], self.size[39]).reshape(-1, 4)[:, 3].max())

    def picture(self):
        tiles = (W // 16, -(-H // 8), 1)
        self.shoot("sightCoarse", W // 2, H // 2)
        self.shoot("sightFine", W // 2, H // 2)
        self.run("surface", tiles)
        self.shoot("rays", W // 2, H // 2)
        if self.effect_count:
            self.shoot("effectSetup", self.effect_count)
        self.run("light", tiles)
        gw, gh = self.tsize[18][:2]
        self.run("glare", (-(-gw // 16), -(-gh // 8), 1))
        self.run("halo", (-(-self.halo_size[0] // 16), -(-self.halo_size[1] // 8), 1))
        self.run("resolveTile", (-(-W // 32), -(-H // 32), 1))
        self.run("shutter", tiles)

    def frame(self, frame, inject=()):
        self.writes(frame)
        self.cloth_slot = self.effect_count = 0
        ready = False
        passes = layout["frames"][frame]["passes"]
        for entry, *a in passes:
            if entry == "transientColor":
                self.effect_count = a[1]
        for entry, *a in passes:
            if entry not in OTHER and not ready:
                self.structures()
                self.ray_block()
                ready = True
            grid = (list(a) + [1, 1])[:3]
            if entry in GEOMETRY or entry in OTHER and entry != "cs_predict" and entry != "publish":
                continue
            if entry == "gunShadow":
                if a[0] > 2000:
                    self.shoot("gunMap", 256, 256)
            elif entry == "cs_predict":
                for k, n in (("panelPredict", 7), ("panelEncode", 168), ("panelGraph", 168), ("panelApply", 7), ("panelEncode", 168),
                             ("panelGraph", 168), ("panelFinish", 7)):
                    self.run(k, (n, 1, 1))
                self.cloth_slot += 1
            elif entry == "publish":
                self.run("panelPublish", (7, 1, 1))
            elif entry == "exchange":
                # A lighting change goes through every vertex for three frames.
                reset = self.step < 4 or self.gather_groups > 1000 or np.any(np.frombuffer(self.uniform, np.float32)[[149, 151]] != 0)
                self.settle = 3 if reset else self.settle
                self.everyone = int(self.settle > 0)
                self.settle = max(0, self.settle - 1)
                self.run(*(("exchange", grid) if self.everyone else ("exchangeSome", (self.gather_groups, 1, 1))))
            elif entry == "estimate":
                vertices = grid  # after the bounce passes, whose light it reads
            elif entry in self.rays:
                if entry == "gather":
                    self.gather_groups = grid[0]
                self.shoot(entry, *(g * b for g, b in zip(grid, self.meta[entry]["block"])))
            else:
                self.run(entry, grid)
        self.run("vertexStage", vertices)
        self.picture()
        self.cu.sync()


def score(r, frames, save=True):
    from PIL import Image
    for f in frames:
        r.load_state(f - 1)
        r.frame(f)
        d = os.path.join(CAP, "state", str(f))
        a = np.fromfile(d + "/t0.bin", np.uint8).reshape(H, W, 4)[..., 2::-1]
        b = r.cu.get(r.tex[0], W * H * 4, np.uint8).reshape(H, W, 4)[..., 2::-1]
        e = np.abs(a.astype(int) - b)
        mse = (e.astype(float) ** 2).mean()
        print(f"{f:5d}  {10 * np.log10(255 ** 2 / mse):6.2f} dB  identical {100 * np.mean(e.max(-1) == 0):5.1f}%  over 8: {int(np.sum(e.max(-1) > 8))} px")
        if save:
            Image.fromarray(np.concatenate([a, b, np.clip(e * 8, 0, 255).astype(np.uint8)], 1)).resize((1920, 360)).save(
                os.path.join(ROOT, "build", f"out_{f}.png"))


if __name__ == "__main__":
    a = sys.argv[1:]
    timing = a[:1] == ["time"]
    frames = [int(x) for x in a[timing:]] or [6, 222, 280, 714, 1501, 3072]
    r = FusedRenderer()
    if timing:
        from profile_rays import profile
        r.load_state(5)
        r.frame(6)
        profile(r, frames)
    else:
        score(r, frames)

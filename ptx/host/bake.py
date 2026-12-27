"""Bake the shoothouse into range.pak for the ARM64 host.

    python host/bake.py

The pak has a hot part, copied to a fixed address, and a cold part mapped
read-only behind it, so every pointer between host structures is a constant.
Device addresses are only known at run time: the hot part carries boot
scripts, lists of driver calls and address fixes that a small interpreter in
range.hex walks once. After that each frame is a fixed set of prebuilt call
records which the machine code patches and fires.
"""
import json, os, struct, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAP, OUT, TEX = (os.path.join(ROOT, "build", k) for k in ("cap", "ptx", "tex"))
BUILD = os.path.join(ROOT, "build", os.environ.get("RANGE_BUILD", "host"))
DIRECT = os.environ.get("DIRECT", "").split()  # parts of the packet that kernels read in host memory

BASE, HOT = 0x10000000000, 1 << 24
COLD = BASE + HOT
FRAME = 672          # bytes of the frame uniform
CLOTH = 1472         # bytes written of a cloth uniform, padded
LAUNCH = 1536        # ray launch block
REBUILD = 16         # frames between full instance rebuilds
BANNER_FIRST, BANNER_COUNT = 97264, 2688
UPDATE, COMPACT, FAST_TRACE, FAST_BUILD = 1, 2, 4, 8
MOVING = FAST_BUILD | UPDATE
BIAS = dict(albedo=-.72, orm=-.5, bump=-.25)
MAIN = dict(objects=30, bones=33, mesh=8, faces=11, nodes=12, bounds=13, observations=14, bounce=15, adjacent=16,
            resolved=15, swept=31, lastObjects=32, bannerHistory=22, effects=34, returnsOut=35, returnsIn=35,
            movingOut=36, movingIn=36, newLinks=37, links=37, newIndirect=38, incoming=38, previousIndirect=39,
            historyOut=39, indices=9)
FABRIC = dict(mesh_topo=17, mesh_geom=18, weights=19, state_vec=20, act_fp16=23, aux_f32=21, pool_i32=24, render_verts=22,
              jobs=25, vertices=8, faces=11)
STRIDE = dict(mesh=48, bounds=32, objects=80, jobs=4)
OPTIX = dict(contextCreate=2, moduleCreate=12, groupCreate=24, groupStack=26, pipelineCreate=27, setStackSize=30,
             memoryUsage=32, accelBuild=33, accelCompact=37, packHeader=48, launch=49)

layout = json.load(open(os.path.join(CAP, "layout.json")))
W, H = layout["width"], layout["height"]
PANELS = (("panelPredict", 7), ("panelEncode", 168), ("panelGraph", 168), ("panelApply", 7), ("panelEncode", 168),
          ("panelGraph", 168), ("panelFinish", 7))


class Dev:
    """An address inside a device arena: slot value plus a constant."""
    def __init__(self, slot, at):
        self.slot, self.at = slot, at

    def __add__(self, k):
        return Dev(self.slot, self.at + k)


class Slot:
    """A value that boot code writes at a known host address."""
    def __init__(self, at, add=0, wide=True):
        self.at, self.add, self.wide = at, add, wide


class Pak:
    CALL, COPY64, COPY32, FIX, LOAD, SPAN = 1, 2, 3, 4, 5, 6
    ZERO, NONZERO, ANY, HRESULT = 0, 1, 2, 3

    def __init__(self):
        self.hot, self.listing = bytearray(64), []
        os.makedirs(BUILD, exist_ok=True)
        self.file = open(os.path.join(BUILD, "range.pak"), "wb")
        self.cold_size = 0
        self.names, self.strings = {}, {}
        self.prologue, self.script, self.fixes = [], [], {}
        self.arenas = {}

    # -- host memory -----------------------------------------------------
    def room(self, size, align=16, name=None):
        self.hot += b"\0" * (-len(self.hot) % align)
        at = BASE + len(self.hot)
        self.hot += b"\0" * size
        if name:
            assert name not in self.names, name
            self.names[name] = at
        return at

    def slot(self, name=None):
        return self.room(8, 8, name)

    def poke(self, at, data):
        self.hot[at - BASE:at - BASE + len(data)] = data

    def text(self, s):
        if s not in self.strings:
            self.strings[s] = self.room(len(s) + 1, 1)
            self.poke(self.strings[s], s.encode())
        return self.strings[s]

    def keep(self, data, align=4096):
        """Read-only bytes in the mapped part."""
        data = data.tobytes() if isinstance(data, np.ndarray) else data
        at = -(-self.cold_size // align) * align
        self.file.seek(HOT + at)
        self.file.write(data)
        self.cold_size = at + len(data)
        return COLD + at

    def record(self, fmt, *values, align=16, name=None, size=0):
        """A host struct whose fields may be device addresses or late values."""
        at = self.room(max(struct.calcsize("<" + fmt), size), align, name)
        self.fill(at, fmt, *values)
        return at

    def fill(self, at, fmt, *values):
        codes = []
        digits = ""
        for c in fmt:
            if c.isdigit():
                digits += c
            else:
                codes += ["x" * int(digits or 1)] if c == "x" else [c] * int(digits or 1)
                digits = ""
        values = iter(values)
        for c in codes:
            if c[0] != "x":
                v = next(values)
                if isinstance(v, Dev):
                    assert c == "Q"
                    self.fixes.setdefault(v.slot, []).append(at)
                    v = v.at
                elif isinstance(v, Slot):
                    self.move(at, v, c == "Q")
                    v = 0
                self.poke(at, struct.pack("<" + c, v))
            at += struct.calcsize("<" + c)

    # -- boot script -----------------------------------------------------
    def move(self, dst, src, wide=True):
        self.script += [self.COPY64 if wide else self.COPY32, dst, src.at, src.add]

    def load(self, dst, src, offset=0):
        """dst = the 64-bit value at (value of slot src) + offset."""
        self.script += [self.LOAD, dst, src, offset]

    def flush(self):
        """Emit pending device address fixes."""
        for slot, places in self.fixes.items():
            self.script += [self.FIX | len(places) << 8, slot, *places]
        self.fixes = {}

    def function(self, name):
        if name not in self.names:
            self.prologue.append((name, self.slot(name)))
        return self.names[name]

    def call(self, fn, *args, check=ZERO, out=0, script=None, vtable=None, label=None):
        """fn: imported name, or the address holding the function or object."""
        self.flush()
        script = self.script if script is None else script
        mask, words = 0, []
        for k, v in enumerate(args):
            if isinstance(v, str):
                v = self.text(v)
            if isinstance(v, (Slot, Dev)):
                add = v.add if isinstance(v, Slot) else v.at
                src = v.at if isinstance(v, Slot) else v.slot
                if add:  # a small temporary keeps the call format simple
                    t = self.slot()
                    script += [self.COPY64, t, src, add]
                    src = t
                mask |= 1 << k
                v = src
            words.append(v & (1 << 64) - 1)
        self.listing.append((len(script), id(script), label or (fn if isinstance(fn, str) else f"{fn:#x}")))
        assert len(args) <= 14
        head = self.CALL | len(args) << 8 | check << 16 | mask << 32
        if vtable is not None:
            head |= 1 << 24 | vtable << 48
        script += [head, self.function(fn) if isinstance(fn, str) else fn, out, *words]

    def cu(self, name, *args, **k):
        self.call(name, *args, **k)

    # -- device memory -----------------------------------------------------
    def arena(self, name):
        self.arenas[name] = [self.slot(name), 0]

    def device(self, arena, size, align=512):
        a = self.arenas[arena]
        a[1] = -(-a[1] // align) * align
        at = Dev(a[0], a[1])
        a[1] += size
        return at


class Range:
    def __init__(self):
        p = self.p = Pak()
        self.meta = json.load(open(os.path.join(OUT, "kernels.json")))
        rays = json.load(open(os.path.join(OUT, "rays.json")))
        self.offsets, self.kinds = rays["offsets"], rays["kinds"]
        self.plan_memory()
        self.libraries()
        self.context()
        self.textures()
        self.programs()
        self.optix()
        self.scene()
        self.banks()
        self.first_pose()
        self.frames()
        self.window()
        self.write()

    # -- layout --------------------------------------------------------------
    def plan_memory(self):
        p = self.p
        p.arena("plain")
        p.arena("packed")
        dev = lambda n, a=512: p.device("plain", n, a)
        # One packet per frame: launch block, then everything the CPU changes.
        self.packet_at = dict(rays=0, objects=LAUNCH, last=LAUNCH + 9040, bounds=LAUNCH + 18080, swept=LAUNCH + 25184, effects=LAUNCH + 29280)
        self.packet_size = LAUNCH + 29280 + 26112
        self.packet = dev(self.packet_size, 4096)
        self.inside = inside = {30: "objects", 32: "last", 13: "bounds", 31: "swept", 34: "effects"}
        self.buf, self.size = {}, {}
        for i, b in enumerate(layout["buffers"]):
            if i in layout["dead"] or i in (10, 26, 27, 28, 29):
                continue
            self.size[i] = b["size"]
            self.buf[i] = self.packet + self.packet_at[inside[i]] if i in inside else dev(b["size"])
        n = W * H
        surface = lambda s: p.device("packed", s, 65536)
        self.tex, self.tsize = {}, {}
        for i, t in enumerate(layout["textures"]):
            if t["mips"] > 1 or i in (8, 9, 10, 11, 12, 16, 17, 19):  # targets of the replaced passes
                continue
            w, h = t["size"][:2]
            px = 8 if t["format"] == "rgba16float" else 4
            self.tex[i], self.tsize[i] = surface(w * h * px), (w, h, px)
        self.surfs = [surface(8 * n), surface(8 * n)]
        self.normals, self.motions, self.coats = surface(4 * n), surface(4 * n), surface(4 * n)
        self.paint, self.lights = surface(8 * n), surface(8 * n)
        self.halo_size = (W // 2, H // 2)
        self.halo = dev(8 * self.halo_size[0] * self.halo_size[1], 4096)
        self.vertices = self.size[8] // 48
        self.skinned, self.raster = dev(16 * self.vertices), dev(64 * self.vertices)
        self.vis, self.quads = dev(4 * n * 2, 4096), dev(80 * 416)
        self.paces = dev(64 * (W // 16) * -(-H // 8))
        self.blank = dev(32)

    # -- driver ----------------------------------------------------------------
    def libraries(self):
        """Prologue entries are emitted last; here only the handles are named."""
        p = self.p
        p.slot("LoadLibraryExA"), p.slot("GetProcAddress")  # stored by the machine code
        p.slot("settle")  # frames that still exchange light everywhere
        self.nvcuda, self.kernel32 = p.slot("nvcuda"), p.slot("kernel32")

    def context(self):
        p = self.p
        self.ctx = p.slot("ctx")
        p.cu("cuInit", 0)
        p.cu("cuCtxCreate_v2", self.ctx, 1, 0)
        self.arena_script = len(p.script)

    def arena_calls(self):
        """Device memory, once the layout is complete."""
        p = self.p
        script = []
        plain, packed = p.arenas["plain"], p.arenas["packed"]
        p.cu("cuMemAlloc_v2", plain[0], plain[1], script=script)
        size = -(-packed[1] // (1 << 21)) << 21
        prop = p.record("IIIiQB7x", 1, 0, 1, 0, 0, 1)
        handle, access = p.slot(), p.record("IiI", 1, 0, 3)
        p.cu("cuMemCreate", handle, size, prop, 0, script=script)
        p.cu("cuMemAddressReserve", packed[0], size, 0, 0, 0, script=script)
        p.cu("cuMemMap", Slot(packed[0]), size, 0, Slot(handle), 0, script=script)
        p.cu("cuMemSetAccess", Slot(packed[0]), size, access, 1, script=script)
        p.cu("cuMemsetD32_v2", Slot(plain[0]), 0, plain[1] // 4, script=script)
        p.cu("cuMemsetD32_v2", Slot(packed[0]), 0, size // 4, script=script)
        self.device_bytes = plain[1] + size
        return script

    def upload(self, dst, data):
        data = data if isinstance(data, bytes) else data.tobytes()
        self.p.cu("cuMemcpyHtoD_v2", dst, self.p.keep(data, 64), len(data))

    def textures(self):
        p = self.p
        self.maps = {}
        desc = lambda flags, bias, aniso, mip: (1, 1, 1, 1, flags, aniso, mip, bias, 0., float(5 if mip else 0))
        for name, key, w, h, srgb in (("albedo", "color", 4096, 4096, 1), ("orm", "orm", 4096, 4096, 0),
                                      ("bump", "normal", 4096, 4096, 0), ("prints", "panels", 3200, 1568, 1)):
            blob = p.keep(open(os.path.join(TEX, key + ".bin"), "rb").read())
            mip = p.slot()
            p.cu("cuMipmappedArrayCreate", mip, p.record("QQQIII", w, h, 0, 1, 4, 0), 6)
            at = 0
            for k in range(6):
                lw, lh, level = w >> k, h >> k, p.slot()
                p.cu("cuMipmappedArrayGetLevel", level, Slot(mip), k)
                c = p.record("QQI4xQQQQQQI4xQQQQQQ", 0, 0, 1, blob + at, 0, 0, lw * 4, 0, 0, 3, 0, 0, Slot(level), 0, lw * 4, lh)
                p.cu("cuMemcpy2DUnaligned_v2", c)
                at += lw * lh * 4
            res = p.record("I4xQ", 1, Slot(mip), size=144)
            for view, bias in ((name, 0.), (name + "_bias", BIAS.get(name))):
                if bias is not None:
                    self.maps[view] = Slot(p.slot())
                    td = p.record("IIIIIIIfff", *desc(2 | 16 * srgb, bias, 4, 1), size=104)
                    p.cu("cuTexObjectCreate", self.maps[view].at, res, td, 0)
        self.samplers = {}
        for i, (ptr, w, h) in {**{i: (self.tex[i], *self.tsize[i][:2]) for i in (18, 20, 21)}, "halo": (self.halo, *self.halo_size)}.items():
            self.samplers[i] = Slot(p.slot())
            res = p.record("I4xQIIQQQ", 3, ptr, 0x10, 4, w, h, w * 8, size=144)
            p.cu("cuTexObjectCreate", self.samplers[i].at, res, p.record("IIIIIIIfff", *desc(2, 0., 0, 0), size=104), 0)

    KERNELS = ("panelPredict panelEncode panelGraph panelApply panelFinish panelPublish skin instances exchange exchangeSome "
               "vertexStage surface light glare halo resolveTile shutter").split()

    def programs(self):
        p = self.p
        self.fn = {}
        for k in self.KERNELS:
            blob = p.keep(open(os.path.join(OUT, k + ".cubin"), "rb").read() + b"\0", 64)
            module = p.slot()
            self.fn[k] = p.slot()
            p.cu("cuModuleLoadDataEx", module, blob, 0, 0, 0, label=f"load {k}")
            p.cu("cuModuleGetFunction", self.fn[k], Slot(module), k)

    # -- ray tracing -------------------------------------------------------------
    RAYS = "sightCoarse sightFine rays gather beamDepth impulseDepth seedReturns spreadReturns gunMap effectSetup".split()

    def rt(self, name, *args, **k):
        self.p.call(self.table + 8 * OPTIX[name], *args, label="optix " + name, **k)

    def optix(self):
        """nvoptix.dll sits beside the CUDA driver's own library."""
        p = self.p
        path, length, module = p.room(520), p.slot(), p.slot()
        p.call("GetModuleHandleA", "nvcudaa64.dll", check=p.NONZERO, out=module)
        p.call("GetModuleFileNameA", Slot(module), path, 512, check=p.NONZERO, out=length)
        p.call("lstrcpyA", Slot(length, path - len("nvcudaa64.dll")), "nvoptix.dll", check=p.NONZERO)
        p.call(p.names["LoadLibraryExA"], path, 0, 8, check=p.NONZERO, out=module, label="load nvoptix.dll")
        query = p.slot()
        p.call(p.names["GetProcAddress"], Slot(module), "optixQueryFunctionTable", check=p.NONZERO, out=query)
        self.table = p.room(480)
        p.call(query, 118, 0, 0, 0, self.table, 480, label="optixQueryFunctionTable")
        self.rtx = p.slot()
        self.rt("contextCreate", 0, 0, self.rtx)
        self.log, self.log_size = p.room(4096, name="log"), p.slot()
        self.sbt, self.pipe = {}, {}
        params = p.text("params")
        for k in self.RAYS:
            text = open(os.path.join(OUT, f"rt_{k}.ptx"), "rb").read()
            graph = 3 if b"weaponBvh" in text or k == "gunMap" else 2
            blob = p.keep(text + b"\0", 64)
            pco = p.record("iIiiI4xQQIiI4x", 0, graph, 0, 2, 0, params, LAUNCH, 0x80000000, 0, 0)
            mco = p.record("iii4xQIIQ8x", 0, 9027, 9040, 0, 0, 0, 0)
            m, g, pipe = p.slot(), p.slot(), p.slot()
            size = lambda: p.move(self.log_size, Slot(self.log_capacity))
            self.log_capacity = p.record("Q", 4096)
            size()
            self.rt("moduleCreate", Slot(self.rtx), mco, pco, blob, len(text), self.log, self.log_size, m)
            size()
            self.rt("groupCreate", Slot(self.rtx), p.record("iIQQ", 9249, 0, Slot(m), p.text("__raygen__" + k), size=56), 1,
                    p.room(8), self.log, self.log_size, g)
            size()
            self.rt("pipelineCreate", Slot(self.rtx), pco, p.record("I", 0, size=20), p.record("Q", Slot(g)), 1, self.log, self.log_size, pipe)
            stack = p.room(32)
            self.rt("groupStack", Slot(g), stack, Slot(pipe))
            self.rt("setStackSize", Slot(pipe), 0, 0, Slot(stack), 2 if graph & 2 else 1)
            head, rec = p.room(32), p.device("plain", 32, 64)
            self.rt("packHeader", Slot(g), head)
            p.cu("cuMemcpyHtoD_v2", rec, head, 32)
            self.pipe[k] = Slot(pipe)
            self.sbt[k] = p.record("QQQIIQII", rec, 0, self.blank, 32, 1, self.blank, 32, 1, size=64)

    def triangles(self, vertices, stride, first, count):
        p = self.p
        vb = p.record("Q", vertices)
        flags = p.record("I", 1)
        return p.record("iiQIIIIQIIIIQQIIQIIII", 0x2141, 0, vb, self.vertices, 0x2121, stride, 0, self.corners + 12 * first, count, 0x2103, 12, 0,
                        0, flags, 1, 0, 0, 0, 0, 0, 0, size=1032)

    def accel(self, inputs, flags):
        """Plan and build one structure; returns what later builds need."""
        p = self.p
        sizes, handle, out, temp = p.room(24), p.slot(), p.slot(), p.slot()
        opt = p.record("Ii12x", flags, 0x2161)
        self.rt("memoryUsage", Slot(self.rtx), opt, inputs, 1, sizes)
        p.cu("cuMemAlloc_v2", out, Slot(sizes))
        p.cu("cuMemAlloc_v2", temp, Slot(sizes + 8))
        emit, prop = 0, None
        if flags & COMPACT:
            prop = p.device("plain", 8, 8)
            emit = p.record("QI4x", prop, 0x2181)
        self.rt("accelBuild", Slot(self.rtx), 0, opt, inputs, 1, Slot(temp), Slot(sizes + 8), Slot(out), Slot(sizes), handle, emit, int(bool(emit)))
        if flags & COMPACT:
            small, tight = p.slot(), p.slot()
            p.cu("cuMemcpyDtoH_v2", small, prop, 8)
            p.cu("cuMemAlloc_v2", tight, Slot(small))
            self.rt("accelCompact", Slot(self.rtx), 0, Slot(handle), Slot(tight), Slot(small), handle)
            p.cu("cuCtxSynchronize")
            p.cu("cuMemFree_v2", Slot(out))
            p.cu("cuMemFree_v2", Slot(temp))
        return dict(handle=handle, out=out, temp=temp, sizes=sizes, inputs=inputs, flags=flags)

    def scene(self):
        p = self.p
        load = lambda i, t: np.fromfile(os.path.join(CAP, "init", f"{i}.bin"), t)
        for i in self.buf:
            path = os.path.join(CAP, "init", f"{i}.bin")
            if os.path.exists(path) and i != 9:
                self.upload(self.buf[i], open(path, "rb").read())
        v = load(8, np.float32).reshape(-1, 12)
        tri = load(9, np.uint32)[:585987].reshape(-1, 3)
        cloth = (tri[:, 0] >= BANNER_FIRST) & (tri[:, 0] < BANNER_FIRST + BANNER_COUNT)
        group = np.where(cloth, 1000, v[tri[:, 0], 3].astype(int))
        order = np.argsort(group, kind="stable")
        tri, group = tri[order], group[order]
        self.corners = p.device("plain", tri.nbytes)
        self.upload(self.corners, tri)
        self.info_rows = []
        for g in np.unique(group):
            at = np.flatnonzero(group == g)
            first, count = int(at[0]), len(at)
            if g == 0:
                self.weapon = (first, count)
                self.info_rows.append((0, first, None))
                continue
            a = self.accel(self.triangles(self.buf[8], 48, first, count), MOVING if g == 1000 else FAST_TRACE | COMPACT)
            if g == 1000:
                self.cloth = a
            self.info_rows.append((1 if g == 1000 else int(g), first, a))
        self.rows = len(self.info_rows)
        self.info, self.inst = p.device("plain", 16 * self.rows), p.device("plain", 80 * self.rows)

    # -- call records --------------------------------------------------------------
    def values(self, entry, i):
        """Every binding of a kernel for frames of parity i."""
        im = dict(positionMap=None, glow=18, rayMap=13, lastReflection=15 - i, reflections=14 + i, displayLast=21 - i, stableImage=20 + i,
                  beamRead=5, beamWrite=5, impulseRead=6, impulseWrite=6, gunDepth=7, outGun=7)
        own = dict(corners=self.corners, raster=self.raster, rasterOut=self.raster, vis=self.vis, visOut=self.vis, skinnedOut=self.skinned,
                   instanceInfo=self.info, instanceInfo_n=self.rows, instancesOut=self.inst, quads=self.quads, quadsOut=self.quads,
                   quads_n=0, everyone_n=0, surf=self.surfs[i], surfOut=self.surfs[i], surfLast=self.surfs[1 - i], normals=self.normals,
                   normalsOut=self.normals, motions=self.motions, motionOut=self.motions, coats=self.coats, coatsOut=self.coats,
                   paint=self.paint, paintOut=self.paint, lights=self.lights, lightOut=self.lights, reflectionOut=self.tex[14 + i],
                   reflectionOut_w=W, glowOut=self.tex[18], glowOut_w=self.tsize[18][0], glowOut_h=self.tsize[18][1],
                   stableOut=self.tex[20 + i], stableOut_w=W, haloOut=self.halo, haloOut_w=self.halo_size[0], haloOut_h=self.halo_size[1],
                   haloMap_t=self.samplers["halo"], mesh_n=self.vertices, paces=self.paces, paceOut=self.paces, screenOut=self.tex[0])
        if entry == "rays":
            own.update(out=self.tex[13], out_w=W // 2, sceneBvh=Slot(self.ias["handle"]), weaponBvh=Slot(self.gas["handle"]))
        table = FABRIC if entry.startswith("panel") else MAIN

        def value(n, kind):
            if n in own:
                return own[n]
            stem = n[:-2]
            if kind == "buffer":
                part = self.inside.get(table[n])
                return Slot(self.shared, i * self.packet_stride + self.packet_at[part]) if part in DIRECT else self.buf[table[n]]
            if kind == "length":
                return self.size[table[stem]] // STRIDE[stem]
            if kind == "texture":
                return self.maps.get(stem) or self.samplers[im[stem]]
            if im.get(n if kind == "image" else stem) is None:
                return 0  # declared by a program that never reads it
            return self.tex[im[n]] if kind == "image" else self.tsize[im[stem]][kind == "height"]
        return value

    def kick(self, name, fn, *args):
        """A 128-byte record: function, fourteen arguments."""
        at = self.p.record("QQ" + "Q" * 14, fn, 0, *args, *[0] * (14 - len(args)), align=64)
        self.at[name] = at
        return at

    def kernel(self, name, entry, grid, i):
        p, m = self.p, self.meta[entry]
        value = self.values(entry, i)
        fields, size = [], 0
        for n, s, kind in m["params"]:
            size = -(-size // (16 if kind == "uniform" else s)) * (16 if kind == "uniform" else s)
            fields.append((n, s, kind, size))
            size += s
        block = p.room(size, 64)
        for n, s, kind, at in fields:
            if kind == "uniform":
                assert at == 0
                self.at[name + ".uniform"] = block
            else:
                p.fill(block + at, "Q" if s == 8 else "I", value(n, kind))
                self.at[f"{name}.{n}"] = block + at
        extra = p.record("QQQQQ", 1, block, 2, p.record("Q", size), 0)
        self.kick(name, Slot(p.function("cuLaunchKernel")), Slot(self.fn[entry]), *grid, *m["block"], 0, 0, 0, extra)

    def ray(self, name, entry, grid):
        block = self.meta[entry]["block"] if entry in ("gather", "beamDepth", "impulseDepth", "seedReturns", "spreadReturns") else (1, 1, 1)
        self.kick(name, Slot(self.table + 8 * OPTIX["launch"]), self.pipe[entry], 0, self.packet, LAUNCH, self.sbt[entry],
                  *(g * b for g, b in zip(grid, block)))

    def refit(self, name, a, op):
        p = self.p
        self.kick(name, Slot(self.table + 8 * OPTIX["accelBuild"]), Slot(self.rtx), 0, p.record("Ii12x", a["flags"], op), a["inputs"], 1,
                  Slot(a["temp"]), Slot(a["sizes"] + 8), Slot(a["out"]), Slot(a["sizes"]), a["handle"], 0, 0)

    def banks(self):
        """All per-frame calls, once for each parity, at the same offsets."""
        p = self.p
        # The moving structures are planned here and built by first_pose.
        first, count = self.weapon
        plan = lambda inputs, flags: dict(handle=p.slot(), out=p.slot(), temp=p.slot(), sizes=p.room(24), inputs=inputs, flags=flags)
        self.gas = plan(self.triangles(self.skinned, 16, first, count), MOVING)
        self.ias = plan(p.record("iiQII", 0x2143, 0, self.inst, self.rows, 0, size=1032), FAST_TRACE | UPDATE)
        p.names["ias"] = self.ias["handle"]
        for a in (self.gas, self.ias):
            opt = p.record("Ii12x", a["flags"], 0x2161)
            self.rt("memoryUsage", Slot(self.rtx), opt, a["inputs"], 1, a["sizes"])
            p.cu("cuMemAlloc_v2", a["out"], Slot(a["sizes"]))
            p.cu("cuMemAlloc_v2", a["temp"], Slot(a["sizes"] + 8))
        for n in ("cuLaunchKernel", "cuMemcpyHtoDAsync_v2", "cuEventRecord", "cuEventSynchronize", "cuEventElapsedTime", "cuEventQuery",
                  "cuCtxSynchronize", "cuMemcpyDtoH_v2"):
            p.function(n)
        # Pinned memory the CPU writes and the GPU copies from, one packet per parity.
        self.ring = p.slot("ring")
        self.packet_stride = -(-self.packet_size // 4096) * 4096
        p.cu("cuMemHostAlloc", self.ring, 2 * self.packet_stride, 4 | 2)
        self.shared = p.slot()
        p.cu("cuMemHostGetDevicePointer_v2", self.shared, Slot(self.ring), 0)
        tiles = (W // 16, -(-H // 8), 1)
        group = lambda n: -(-n // 64)
        banks = []
        for i in (0, 1):
            p.room(0, 4096)
            start = p.room(0)
            self.at = {}
            for k, (entry, n) in enumerate(PANELS):
                self.kernel(f"cloth{k}", entry, (n, 1, 1), i)
            self.kernel("publish", "panelPublish", (7, 1, 1), i)
            self.kernel("skin", "skin", (505, 1, 1), i)
            self.refit("refitWeapon", self.gas, 0x2162)
            self.refit("refitCloth", self.cloth, 0x2162)
            self.kernel("instances", "instances", (group(self.rows), 1, 1), i)
            self.refit("refitScene", self.ias, 0x2162)
            self.refit("buildScene", self.ias, 0x2161)
            self.kernel("exchange", "exchange", (group(self.vertices), 1, 1), i)
            self.kernel("exchangeSome", "exchangeSome", (329, 1, 1), i)
            self.kernel("vertexStage", "vertexStage", (group(self.vertices), 1, 1), i)
            for k in ("surface", "light", "shutter"):
                self.kernel(k, k, tiles, i)
            gw, gh = self.tsize[18][:2]
            self.kernel("glare", "glare", (-(-gw // 16), -(-gh // 8), 1), i)
            self.kernel("halo", "halo", (-(-self.halo_size[0] // 16), -(-self.halo_size[1] // 8), 1), i)
            self.kernel("resolveTile", "resolveTile", (-(-W // 32), -(-H // 32), 1), i)
            half = (W // 2, H // 2, 1)
            for k, g in dict(sightCoarse=half, sightFine=half, rays=half, gather=(329, 1, 1), beamDepth=(40, 40, 1), impulseDepth=(12, 12, 1),
                             seedReturns=(2, 1, 1), spreadReturns=(group(self.vertices), 1, 1), gunMap=(256, 256, 1), effectSetup=(1, 1, 1)).items():
                self.ray(k, k, g)
            host = Slot(self.ring, i * self.packet_stride)
            self.kick("send", Slot(p.function("cuMemcpyHtoDAsync_v2")), self.packet, host, self.packet_size, 0)
            done, begun = p.slot(), p.slot()
            p.cu("cuEventCreate", done, 0)
            p.cu("cuEventCreate", begun, 0)
            self.kick("begin", Slot(p.function("cuEventRecord")), Slot(begun), 0)
            self.kick("end", Slot(p.function("cuEventRecord")), Slot(done), 0)
            self.kick("wait", Slot(p.function("cuEventSynchronize")), Slot(done))
            elapsed = p.record("I", 0)
            self.at["elapsed"] = elapsed
            self.kick("time", Slot(p.function("cuEventElapsedTime")), elapsed, Slot(begun), Slot(done))
            self.kick("flush", Slot(p.function("cuEventQuery")), Slot(done))
            self.at["packet"] = p.record("Q", host)
            # The launch block: constants now, the frame uniform every frame.
            block = p.room(LAUNCH, 64)
            value = self.values("rays", i)
            for n, off in self.offsets.items():
                size, kind = self.kinds[n]
                p.fill(block + off, "Q" if size == 8 else "I", value(n, kind))
            self.at["block"] = block
            banks.append((start, {k: v - start for k, v in self.at.items()}))
        assert banks[0][1] == banks[1][1]
        self.bank = banks[0][0]
        self.bank_stride = banks[1][0] - banks[0][0]
        self.at = banks[0][1]

    def first_pose(self):
        """Pose, structures and packets for the first frame."""
        p = self.p
        at = lambda k: self.bank + self.at[k]
        uniform, objects = self.write_of(0, 10), self.write_of(0, 30)
        for k in ("skin", "instances"):
            p.poke(at(k + ".uniform"), uniform)
        self.upload(self.packet + self.packet_at["objects"], objects)
        p.call("RtlMoveMemory", Slot(self.ring, self.packet_at["objects"]), p.keep(objects), len(objects), check=p.ANY)
        fire = lambda k: p.call(at(k), *[Slot(at(k) + 16 + 8 * j) for j in range(14)], label="fire " + k)
        fire("skin")
        for a in (self.gas,):
            self.build_now(a)
        rows = p.room(16 * self.rows)
        p.poke(rows, b"".join(struct.pack("<IIQ", o, first, 0) for o, first, _ in self.info_rows))
        for k, (_, _, a) in enumerate(self.info_rows):
            p.move(rows + 16 * k + 8, Slot((a or self.gas)["handle"]))
        p.cu("cuMemcpyHtoD_v2", self.info, rows, 16 * self.rows)
        fire("instances")
        self.build_now(self.ias)
        for i in (0, 1):
            block = at("block") + i * self.bank_stride
            for n, a in (("sceneBvh", self.ias), ("weaponBvh", self.gas)):
                p.move(block + self.offsets[n], Slot(a["handle"]))
            p.call("RtlMoveMemory", Slot(self.ring, i * self.packet_stride), block, LAUNCH, check=p.ANY)
        p.cu("cuCtxSynchronize")

    def build_now(self, a):
        p = self.p
        self.rt("accelBuild", Slot(self.rtx), 0, p.record("Ii12x", a["flags"], 0x2161), a["inputs"], 1, Slot(a["temp"]), Slot(a["sizes"] + 8),
                Slot(a["out"]), Slot(a["sizes"]), a["handle"], 0, 0)

    # -- the tour --------------------------------------------------------------------
    def write_of(self, frame, buffer):
        for i, _, n, at in layout["frames"][frame]["writes"]:
            if i == buffer:
                return self.stream[at:at + n].tobytes()

    stream = np.memmap(os.path.join(CAP, "stream.bin"), np.uint8, "r")
    PARTS = dict(uniform=0, objects=FRAME, bounds=FRAME + 9040, cloth=FRAME + 9040 + 7104, swept=FRAME + 9040 + 7104 + 3 * CLOTH)

    def frames(self):
        """One 48-byte record per frame plus its packed CPU data."""
        p = self.p
        pad = lambda b, n=None: (b or b"").ljust(n or -(-len(b or b"") // 16) * 16, b"\0")
        rows, blob, last = [], [], 0
        captured = set(map(int, os.listdir(os.path.join(CAP, "state"))))
        at = 0
        base = COLD + -(-p.cold_size // 4096) * 4096
        for f, frame in enumerate(layout["frames"]):
            passes = {}
            for e, *a in frame["passes"]:
                passes.setdefault(e, []).append(a)
            get = lambda i: self.write_of(f, i)
            swept, effects = pad(get(31)), pad(get(34))
            data = get(10) + get(30) + get(13) + b"".join(pad(get(26 + k), CLOTH) for k in range(3)) + swept + effects
            gun = passes.get("gunShadow", [[0]])[0][0] > 2000
            flags = ("beamDepth" in passes) | gun << 1 | ("spreadReturns" in passes) << 2 | (f in captured) << 3
            effect = passes.get("transientColor", [[0, 0]])[0][1]
            pulse = passes.get("impulseDepth", [[0, 0, 0]])[0][2]
            seeds = passes.get("seedReturns", [[0, 0]])[0][1]
            rows.append(struct.pack("<QQ8I", base + at, (last or base + at) + FRAME, len(swept), len(effects), flags, len(passes.get("cs_predict", [])),
                                    passes["gather"][0][0], effect, pulse, seeds))
            last = base + at
            blob.append(data)
            at += len(data)
        assert p.keep(b"".join(blob)) == base
        self.count = len(rows)
        self.records = p.room(48 * self.count, 64)
        p.poke(self.records, b"".join(rows))
        self.times = p.room(16 * 4096, 64)
        p.room(FRAME, 64, "live")   # the uniform of the frame being recorded
        p.room(256, 64, "view")     # free camera, see range.py

    # -- window ----------------------------------------------------------------------
    WINDOW = {"user32.dll": ["SetProcessDpiAwarenessContext", "RegisterClassExA", "CreateWindowExA", "DefWindowProcA", "PeekMessageA",
                             "TranslateMessage", "DispatchMessageA", "GetAsyncKeyState", "GetCursorPos", "GetForegroundWindow",
                             "SetWindowTextA", "wsprintfA", "LoadCursorA", "AdjustWindowRectEx"],
              "d3d11.dll": ["D3D11CreateDeviceAndSwapChain"],
              "kernel32.dll": ["CreateWaitableTimerExW", "SetWaitableTimer", "WaitForSingleObject"]}

    def window(self):
        """A second boot script: the window, its swap chain and the present calls."""
        p = self.p
        for n in ("cuGraphicsD3D11RegisterResource", "cuGraphicsMapResources", "cuGraphicsSubResourceGetMappedArray",
                  "cuGraphicsUnmapResources", "cuMemcpy2DAsync_v2"):
            p.function(n)
        p.flush()
        main, p.script = p.script, []
        for dll, names in self.WINDOW.items():
            h = p.slot()
            p.call(p.names["LoadLibraryExA"], dll, 0, 0x800, check=p.NONZERO, out=h, label="load " + dll)
            for n in names:
                p.call(p.names["GetProcAddress"], Slot(h), n, check=p.NONZERO, out=p.slot(n), label="find " + n)
        p.slot("wndproc")
        p.call("SetProcessDpiAwarenessContext", (1 << 64) - 4, check=p.ANY)
        cursor, hwnd = p.slot(), p.slot("hwnd")
        p.call("LoadCursorA", 0, 32512, check=p.ANY, out=cursor)
        cls = p.text("NePTRange20")
        p.call("RegisterClassExA", p.record("IIQiiQQQQQQQ", 80, 3, Slot(p.names["wndproc"]), 0, 0, 0, 0, Slot(cursor), 0, 0, cls, 0), check=p.NONZERO)
        style = 0x00CF0000
        rect = p.record("iiii", 0, 0, W, H)
        p.call("AdjustWindowRectEx", rect, style, 0, 0, check=p.NONZERO)
        width, height = p.slot(), p.slot()
        for size, lo, hi in ((width, rect, rect + 8), (height, rect + 4, rect + 12)):
            p.script += [p.SPAN, size, lo, hi]  # right - left, bottom - top
        p.call("CreateWindowExA", 0, cls, "NePT Range 20", style | 0x10000000, 60, 40, Slot(width), Slot(height), 0, 0, 0, 0, check=p.NONZERO, out=hwnd)
        chain, device, context, back, tex = p.slot(), p.slot(), p.slot(), p.slot(), p.slot()
        desc = p.record("IIIIIIIIIII4xQIIII", W, H, 0, 0, 87, 0, 0, 1, 0, 0x20, 3, Slot(hwnd), 1, 4, 2048, 0)
        p.call("D3D11CreateDeviceAndSwapChain", 0, 1, 0, 0x20, 0, 0, 7, desc, chain, device, 0, context, check=p.HRESULT)
        guid = p.record("IHHBBBBBBBB", 0x6f15aaf2, 0xd208, 0x4e89, 0x9a, 0xb4, 0x48, 0x95, 0x35, 0xd3, 0x4f, 0x9c)
        p.call(chain, Slot(chain), 0, guid, back, check=p.HRESULT, vtable=9, label="GetBuffer")
        p.call(device, Slot(device), p.record("IIIIIIIIIII", W, H, 1, 1, 87, 1, 0, 0, 0x28, 0, 0), 0, tex, check=p.HRESULT, vtable=5, label="CreateTexture2D")
        res = p.slot()
        p.cu("cuGraphicsD3D11RegisterResource", res, Slot(tex), 0)

        def method(obj, index):
            table, fn = p.slot(), p.slot()
            p.load(table, obj)
            p.load(fn, table, 8 * index)
            return Slot(fn)

        copy = p.room(128, 16)
        p.fill(copy, "QQI4xQQQQQQI4xQQQQQQ", 0, 0, 2, 0, self.tex[0], 0, W * 4, 0, 0, 3, 0, 0, 0, 0, W * 4, H)
        kick = lambda name, fn, *args: p.record("QQ" + "Q" * 14, fn, 0, *args, *[0] * (14 - len(args)), align=64, name=name)
        kick("show.map", Slot(p.function("cuGraphicsMapResources")), 1, res, 0)
        kick("show.array", Slot(p.function("cuGraphicsSubResourceGetMappedArray")), copy + 96, Slot(res), 0, 0)
        kick("show.copy", Slot(p.function("cuMemcpy2DAsync_v2")), copy, 0)
        kick("show.unmap", Slot(p.function("cuGraphicsUnmapResources")), 1, res, 0)
        kick("show.move", method(context, 47), Slot(context), Slot(back), Slot(tex))
        kick("show.present", method(chain, 8), Slot(chain), 1, 0)
        timer = p.slot("timer")
        p.call("CreateWaitableTimerExW", 0, 0, 2, 0x1F0003, check=p.NONZERO, out=timer)
        p.flush()
        p.script.append(0)
        self.show, p.script = p.script, main

    # -- output ----------------------------------------------------------------------
    def write(self):
        p = self.p
        p.flush()
        end = [0]
        body = p.script[:self.arena_script] + self.arena_calls() + p.script[self.arena_script:] + end
        shift = len(body) - len(p.script) - 1
        # Imports come first; asking for them may not add new ones.
        head = []
        p.call(p.names["LoadLibraryExA"], "nvcuda.dll", 0, 0x800, check=p.NONZERO, out=self.nvcuda, script=head)
        p.call(p.names["LoadLibraryExA"], "kernel32.dll", 0, 0x800, check=p.NONZERO, out=self.kernel32, script=head)
        for name, slot in list(p.prologue):
            p.call(p.names["GetProcAddress"], Slot(self.nvcuda if name.startswith("cu") else self.kernel32), name, check=p.NONZERO, out=slot,
                   script=head, label="find " + name)
        script = head + body
        show = p.room(8 * len(self.show), 64)
        p.poke(show, struct.pack(f"<{len(self.show)}Q", *(w & (1 << 64) - 1 for w in self.show)))
        boot = p.room(8 * len(script), 64)
        p.poke(boot, struct.pack(f"<{len(script)}Q", *(w & (1 << 64) - 1 for w in script)))
        where = {id(head): 0, id(p.script): 0, id(self.show): 0}
        with open(os.path.join(BUILD, "boot.txt"), "w") as f:
            for at, kind, label in p.listing:
                off = where.get(kind)
                if kind == id(p.script):
                    at += len(head) + (shift if at >= self.arena_script else 0)
                if off is not None:
                    f.write(f"{(show if kind == id(self.show) else boot) + 8 * at:#x} {label}\n")
        import zlib
        stamp = zlib.crc32(bytes(p.hot)) << 8 | 0x4e
        p.poke(BASE, struct.pack("<Q", stamp))
        hot = bytes(p.hot).ljust(-(-len(p.hot) // 65536) * 65536, b"\0")
        assert len(hot) <= HOT
        p.file.seek(0)
        p.file.write(hot)
        p.file.close()
        self.layout = dict(show=show, period=3301, base=BASE, hot=len(hot), cold=p.cold_size, boot=boot, bank=self.bank, bank_stride=self.bank_stride, at=self.at,
                           packet=self.packet_at, packet_size=self.packet_size, parts=self.PARTS, records=self.records, times=self.times,
                           count=self.count, names=p.names, rebuild=REBUILD, width=W, height=H, frame=FRAME, cloth=CLOTH,
                           output=[self.tex[0].slot, self.tex[0].at], uniforms=[k for k in self.at if k.endswith(".uniform")],
                           blocks={k: self.meta[k]["block"] for k in ("gather", "impulseDepth", "seedReturns")}, stamp=stamp)
        json.dump(self.layout, open(os.path.join(BUILD, "layout.json"), "w"), indent=1)
        print(f"range.pak: hot {len(hot) >> 10} KiB, cold {p.cold_size >> 20} MiB, boot {len(script)} words, "
              f"bank {self.bank_stride} bytes, device {self.device_bytes >> 20} MiB")


if __name__ == "__main__":
    Range()

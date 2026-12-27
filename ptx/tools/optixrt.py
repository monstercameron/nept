"""Minimal ctypes runtime for the OptiX functions inside the display driver.

The renderer only uses ray generation programs with inline traversal, so
there are no miss, hit or callable programs and one shared SBT record each.
Struct layouts follow OptiX ABI 118.
"""
import ctypes as C, glob, os, struct
import numpy as np
from cudart import P, U64, SZ, U32, cuMemFree

ABI, ENTRIES = 118, 60
FN = dict(errorString=1, contextCreate=2, setCacheEnabled=6, moduleCreate=12, groupCreate=24, groupStack=26, pipelineCreate=27, setStackSize=30,
          memoryUsage=32, accelBuild=33, accelCompact=37, packHeader=48, launch=49)
UPDATE, COMPACT, FAST_TRACE, FAST_BUILD = 1, 2, 4, 8


def driver():
    root = os.path.join(os.environ["SystemRoot"], "System32")
    found = glob.glob(os.path.join(root, "nvoptix.dll")) + glob.glob(os.path.join(root, "DriverStore", "FileRepository", "nv*", "nvoptix.dll"))
    if not found:
        raise OSError("nvoptix.dll not found")
    return max(found, key=os.path.getmtime)


class Accel:
    def __init__(self, handle, buffer, size, temp, inputs, options, keep):
        self.handle, self.buffer, self.size, self.temp = handle, buffer, size, temp
        self.inputs, self.options, self.keep = inputs, options, keep


class Optix:
    def __init__(self, cu):
        self.cu = cu
        self.dll = C.WinDLL(driver())
        table = (P * ENTRIES)()
        r = self.dll.optixQueryFunctionTable(ABI, 0, 0, 0, table, SZ(C.sizeof(table)))
        if r:
            raise OSError(f"optixQueryFunctionTable {r}")
        self.table = table
        self.log = C.create_string_buffer(65536)
        self.context = P()
        self.call("contextCreate", None, None, C.byref(self.context))
        self.pipelines = []

    def call(self, name, *args, log=False):
        types = [type(a) if isinstance(a, (U64, SZ, P)) and type(a) is not P else U32 if isinstance(a, int) else P for a in args]
        r = C.WINFUNCTYPE(C.c_int, *types)(self.table[FN[name]])(*args)
        if r:
            msg = C.WINFUNCTYPE(C.c_char_p, C.c_int)(self.table[1])(r).decode()
            raise RuntimeError(f"optix {name}: {msg}" + (" " + self.log.value.decode(errors="replace")[:3000] if log else ""))

    # -- programs --------------------------------------------------------
    def pipeline(self, texts, launch_bytes, graph=3, registers=0):
        """texts: {name: ptx}. Returns {name: sbt} sharing one pipeline."""
        name = C.create_string_buffer(b"params")
        keep = [name]
        pco = C.create_string_buffer(struct.pack("<iIiiI4xQQIiI4x", 0, graph, 0, 2, 0, C.addressof(name), launch_bytes, 0x80000000, 0, 0), 56)
        mco = C.create_string_buffer(struct.pack("<iii4xQIIQ8x", registers, 9027, 9040, 0, 0, 0, 0), 48)
        groups = []
        for k, text in texts.items():
            m, n = P(), SZ(len(self.log))
            data = text.encode()
            self.call("moduleCreate", self.context, mco, pco, data, SZ(len(data)), self.log, C.byref(n), C.byref(m), log=True)
            entry = C.create_string_buffer(b"__raygen__" + k.encode())
            desc = C.create_string_buffer(struct.pack("<iIQQ", 9249, 0, m.value, C.addressof(entry)), 56)
            opt = C.create_string_buffer(8)
            g, n = P(), SZ(len(self.log))
            self.call("groupCreate", self.context, desc, 1, opt, self.log, C.byref(n), C.byref(g), log=True)
            groups.append(g.value)
            keep += [entry, m]
        arr = (P * len(groups))(*groups)
        link = C.create_string_buffer(struct.pack("<I", 0), 20)
        pipe, n = P(), SZ(len(self.log))
        self.call("pipelineCreate", self.context, pco, link, arr, len(groups), self.log, C.byref(n), C.byref(pipe), log=True)
        stack = 0
        for g in groups:
            sizes = (C.c_uint * 7)()
            self.call("groupStack", P(g), sizes, pipe)
            stack = max(stack, sizes[0])
        self.stack = {**getattr(self, "stack", {}), **{k: stack for k in texts}}
        self.call("setStackSize", pipe, 0, 0, stack, 2 if graph & 2 else 1)
        out = {}
        blank = self.cu.alloc(32)
        for k, g in zip(texts, groups):
            head = C.create_string_buffer(32)
            self.call("packHeader", P(g), head)
            rec = self.cu.alloc(32)
            self.cu.put(rec, head.raw)
            out[k] = (pipe, C.create_string_buffer(struct.pack("<QQQIIQII", rec, 0, blank, 32, 1, blank, 32, 1), 64))
        self.keep = getattr(self, "keep", []) + keep
        return out

    def launch(self, program, params, size, w, h=1, d=1, stream=None):
        pipe, sbt = program
        self.call("launch", pipe, stream, U64(params), SZ(size), sbt, w, h, d)

    # -- acceleration structures -----------------------------------------
    def triangles(self, vertices, count, stride, indices, tris):
        """OptixBuildInput for an indexed triangle range."""
        vb, flags = (U64 * 1)(vertices), (C.c_uint * 1)(1)  # any-hit disabled
        body = struct.pack("<QIIIIQIIIIQQIIQIIII48x", C.addressof(vb), count, 0x2121, stride, 0, indices, tris, 0x2103, 12, 0,
                           0, C.addressof(flags), 1, 0, 0, 0, 0, 0, 0)
        return struct.pack("<ii", 0x2141, 0) + body.ljust(1024, b"\0"), [vb, flags]

    def instances(self, pointer, count):
        return struct.pack("<ii", 0x2143, 0) + struct.pack("<QII", pointer, count, 0).ljust(1024, b"\0"), []

    def build(self, item, flags, stream=None):
        data, keep = item
        inputs = C.create_string_buffer(data, 1032)
        options = C.create_string_buffer(struct.pack("<Ii", flags, 0x2161), 20)
        sizes = (C.c_uint64 * 3)()
        self.call("memoryUsage", self.context, options, inputs, 1, sizes)
        out, temp = self.cu.alloc(sizes[0]), self.cu.alloc(max(sizes[1], sizes[2]))
        a = Accel(U64(), out, sizes[0], (temp, max(sizes[1], sizes[2])), inputs, options, keep)
        if flags & COMPACT:
            prop = self.cu.alloc(8)
            emit = C.create_string_buffer(struct.pack("<QI4x", prop, 0x2181), 16)
            self._build(a, stream, emit)
            self.cu.sync()
            small = int(self.cu.get(prop, 8, np.uint64)[0])
            if small < a.size:
                buf, h = self.cu.alloc(small), U64()
                self.call("accelCompact", self.context, stream, a.handle, U64(buf), SZ(small), C.byref(h))
                self.cu.sync()
                cuMemFree(a.buffer)
                a.buffer, a.size, a.handle = buf, small, h
        else:
            self._build(a, stream)
        return a

    def _build(self, a, stream=None, emit=None):
        self.call("accelBuild", self.context, stream, a.options, a.inputs, 1, U64(a.temp[0]), SZ(a.temp[1]), U64(a.buffer), SZ(a.size),
                  C.byref(a.handle), emit, 1 if emit else 0)

    def rebuild(self, a, update=False, stream=None):
        struct.pack_into("<i", a.options, 4, 0x2162 if update else 0x2161)
        self._build(a, stream)

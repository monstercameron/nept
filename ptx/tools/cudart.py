"""Small ctypes layer over nvcuda.dll for the verification harness."""
import ctypes as C
import struct
import numpy as np

cu = C.WinDLL("nvcuda.dll")
U64, U32, I32, SZ, P = C.c_uint64, C.c_uint32, C.c_int, C.c_size_t, C.c_void_p


class CudaError(RuntimeError):
    pass


def bind(name, *types):
    f = getattr(cu, name)
    f.argtypes, f.restype = types, C.c_int

    def call(*a):
        r = f(*a)
        if r:
            text = C.c_char_p()
            cu.cuGetErrorString(r, C.byref(text))
            raise CudaError(f"{name}: {r} {text.value.decode() if text.value else ''}")
    return call


cuInit = bind("cuInit", U32)
cuCtxCreate = bind("cuCtxCreate_v2", P, U32, I32)
cuModuleLoadData = bind("cuModuleLoadDataEx", P, P, U32, P, P)
cuModuleGetFunction = bind("cuModuleGetFunction", P, P, C.c_char_p)
cuModuleGetGlobal = bind("cuModuleGetGlobal_v2", P, P, P, C.c_char_p)
cuMemAlloc = bind("cuMemAlloc_v2", P, SZ)
cuMemFree = bind("cuMemFree_v2", U64)
cuMemHostAlloc = bind("cuMemHostAlloc", P, SZ, U32)
cuMemcpyHtoD = bind("cuMemcpyHtoD_v2", U64, P, SZ)
cuMemcpyDtoH = bind("cuMemcpyDtoH_v2", P, U64, SZ)
cuMemcpyDtoD = bind("cuMemcpyDtoD_v2", U64, U64, SZ)
cuMemcpyHtoDAsync = bind("cuMemcpyHtoDAsync_v2", U64, P, SZ, P)
cuMemsetD32 = bind("cuMemsetD32_v2", U64, U32, SZ)
cuLaunchKernel = bind("cuLaunchKernel", P, U32, U32, U32, U32, U32, U32, U32, P, P, P)
cuCtxSynchronize = bind("cuCtxSynchronize")
cuStreamCreate = bind("cuStreamCreate", P, U32)
cuStreamWaitEvent = bind("cuStreamWaitEvent", P, P, U32)
cuEventCreate = bind("cuEventCreate", P, U32)
cuEventRecord = bind("cuEventRecord", P, P)
cuEventSynchronize = bind("cuEventSynchronize", P)
cuEventDestroy = bind("cuEventDestroy_v2", P)
cuEventElapsedTime = bind("cuEventElapsedTime_v2" if hasattr(cu, "cuEventElapsedTime_v2") else "cuEventElapsedTime", P, P, P)
cuDeviceGetAttribute = bind("cuDeviceGetAttribute", P, I32, I32)
cuMemGetAllocationGranularity = bind("cuMemGetAllocationGranularity", P, P, I32)
cuMemCreate = bind("cuMemCreate", P, SZ, P, U64)
cuMemGetAllocationPropertiesFromHandle = bind("cuMemGetAllocationPropertiesFromHandle", P, U64)
cuMemAddressReserve = bind("cuMemAddressReserve", P, SZ, SZ, U64, U64)
cuMemMap = bind("cuMemMap", U64, SZ, SZ, U64, U64)
cuMemSetAccess = bind("cuMemSetAccess", U64, SZ, P, SZ)
cuMipmappedArrayCreate = bind("cuMipmappedArrayCreate", P, P, U32)
cuMipmappedArrayGetLevel = bind("cuMipmappedArrayGetLevel", P, P, U32)
cuMemcpy2D = bind("cuMemcpy2DUnaligned_v2", P)
cuTexObjectCreate = bind("cuTexObjectCreate", P, P, P, P)
cuModuleGetTexRef = None


class Memcpy2D(C.Structure):
    _fields_ = [
        ("srcX", SZ), ("srcY", SZ), ("srcType", U32), ("srcHost", P), ("srcDevice", U64), ("srcArray", P),
        ("srcPitch", SZ), ("dstX", SZ), ("dstY", SZ), ("dstType", U32), ("dstHost", P), ("dstDevice", U64),
        ("dstArray", P), ("dstPitch", SZ), ("width", SZ), ("height", SZ)]


class Array3D(C.Structure):
    _fields_ = [("w", SZ), ("h", SZ), ("d", SZ), ("format", U32), ("channels", U32), ("flags", U32)]


class TexDesc(C.Structure):
    _fields_ = [("address", U32 * 3), ("filter", U32), ("flags", U32), ("aniso", U32), ("mipFilter", U32),
                ("bias", C.c_float), ("minLevel", C.c_float), ("maxLevel", C.c_float), ("border", C.c_float * 4),
                ("reserved", I32 * 12)]


class Pitch2D(C.Structure):
    _fields_ = [("ptr", U64), ("format", U32), ("channels", U32), ("w", SZ), ("h", SZ), ("pitch", SZ)]


class ResUnion(C.Union):
    _fields_ = [("mip", P), ("pitch2d", Pitch2D), ("reserved", I32 * 32)]


class ResDesc(C.Structure):
    _fields_ = [("type", U32), ("res", ResUnion), ("flags", U32)]


class Cuda:
    def __init__(self):
        cuInit(0)
        self.ctx = P()
        cuCtxCreate(C.byref(self.ctx), 0, 0)
        self.keep = []

    def alloc(self, size, zero=True):
        p = U64()
        cuMemAlloc(C.byref(p), max(int(size), 16))
        if zero:
            cuMemsetD32(p.value, 0, (int(size) + 3) // 4)
        return p.value

    def attribute(self, k):
        v = I32()
        cuDeviceGetAttribute(C.byref(v), k, 0)
        return v.value

    def alloc_compressible(self, size):
        """Device memory the hardware may compress on its way to DRAM."""
        prop = (C.c_ubyte * 32)()
        struct.pack_into("<IIIiQB", prop, 0, 1, 0, 1, 0, 0, 1)
        grain = SZ()
        cuMemGetAllocationGranularity(C.byref(grain), prop, 0)
        size = -(-int(size) // grain.value) * grain.value
        h, va = U64(), U64()
        cuMemCreate(C.byref(h), size, prop, 0)
        got = (C.c_ubyte * 32)()
        cuMemGetAllocationPropertiesFromHandle(got, h)
        if not got[24]:
            raise CudaError("allocation is not compressible")
        cuMemAddressReserve(C.byref(va), size, 0, 0, 0)
        cuMemMap(va, size, 0, h, 0)
        access = C.create_string_buffer(struct.pack("<IiI", 1, 0, 3), 12)
        cuMemSetAccess(va, size, access, 1)
        cuMemsetD32(va.value, 0, size // 4)
        return va.value

    def put(self, ptr, data, offset=0):
        a = np.ascontiguousarray(data) if isinstance(data, np.ndarray) else np.frombuffer(data, np.uint8)
        cuMemcpyHtoD(ptr + offset, a.ctypes.data, a.nbytes)

    def get(self, ptr, size, dtype=np.float32):
        a = np.empty(int(size) // np.dtype(dtype).itemsize, dtype)
        cuMemcpyDtoH(a.ctypes.data, ptr, a.nbytes)
        return a

    def module(self, path):
        data = open(path, "rb").read() + b"\0"
        m = P()
        cuModuleLoadData(C.byref(m), data, 0, None, None)
        self.keep.append(data)
        return m

    def function(self, module, name):
        f = P()
        cuModuleGetFunction(C.byref(f), module, name.encode())
        return f

    def launch(self, f, grid, block, params, stream=None):
        """Pass a packed parameter block."""
        buf = C.create_string_buffer(params, len(params))
        size = SZ(len(params))
        extra = (P * 5)(1, C.cast(buf, P), 2, C.cast(C.pointer(size), P), 0)
        cuLaunchKernel(f, *grid, *block, 0, stream, None, extra)

    def sync(self):
        cuCtxSynchronize()

    def event(self):
        e = P()
        cuEventCreate(C.byref(e), 0)
        return e

    def elapsed(self, a, b):
        t = C.c_float()
        cuEventElapsedTime(C.byref(t), a, b)
        return t.value

    def time(self, work):
        """Milliseconds between two events around work()."""
        a, b = self.event(), self.event()
        cuEventRecord(a, None)
        work()
        cuEventRecord(b, None)
        cuEventSynchronize(b)
        t = self.elapsed(a, b)
        cuEventDestroy(a), cuEventDestroy(b)
        return t

    def linear_texture(self, ptr, w, h, channels=4, pitch=None):
        """Bilinear, normalized lookup into packed half4 rows."""
        r = ResDesc()
        r.type = 3
        r.res.pitch2d = Pitch2D(ptr, 0x10, channels, w, h, pitch or w * 2 * channels)
        t = TexDesc()
        t.address[:] = (1, 1, 1)
        t.filter, t.flags = 1, 2
        out = U64()
        cuTexObjectCreate(C.byref(out), C.byref(r), C.byref(t), None)
        return out.value

    def mip_texture(self, blob, w, h, srgb, levels=6, aniso=4, bias=0.0, flags=0):
        d = Array3D(w, h, 0, 1, 4, 0)
        m = P()
        cuMipmappedArrayCreate(C.byref(m), C.byref(d), levels)
        at = 0
        for k in range(levels):
            lw, lh = w >> k, h >> k
            level = P()
            cuMipmappedArrayGetLevel(C.byref(level), m, k)
            c = Memcpy2D(srcType=1, srcHost=blob.ctypes.data + at, srcPitch=lw * 4, dstType=3, dstArray=level, width=lw * 4, height=lh)
            cuMemcpy2D(C.byref(c))
            at += lw * lh * 4
        return self.mip_view(m, srgb, levels, aniso, bias, flags), m

    def mip_view(self, m, srgb, levels=6, aniso=4, bias=0.0, flags=0):
        r = ResDesc()
        r.type = 1
        r.res.mip = m
        t = TexDesc()
        t.address[:] = (1, 1, 1)
        t.filter, t.mipFilter = 1, 1
        t.flags = 2 | (16 if srgb else 0) | flags
        t.bias = bias
        t.aniso, t.maxLevel = aniso, levels - 1
        out = U64()
        cuTexObjectCreate(C.byref(out), C.byref(r), C.byref(t), None)
        return out.value


def pack(params, values):
    """Pack kernel parameters at their natural alignment, in declaration order."""
    out = b""
    for name, size, kind in params:
        align = 16 if kind == "uniform" else size
        out += b"\0" * (-len(out) % align)
        v = values[name]
        if kind == "uniform":
            out += bytes(v[:size]).ljust(size, b"\0")
        else:
            out += struct.pack("<Q" if size == 8 else "<I", v & (2 ** 64 - 1))
    return out

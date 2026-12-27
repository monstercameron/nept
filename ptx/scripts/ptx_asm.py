#!/usr/bin/env python3
"""
1:1 Direct NVIDIA PTX Assembly Emitter for Blackwell RTX Spark N1X (sm_121, PTX ISA 8.8).

Zero CUDA C++, zero NVCC, zero LLVM IR. Every instruction emitted is an explicit
NVIDIA PTX instruction assembled directly by `ptxas -arch=sm_121 -O3` or JITed by `nvcuda.dll`.

Provides clean symbolic virtual registers (%fN, %rN, %rdN, %pN), vector helpers (vec2/vec3/vec4),
exact baked MLP emitters (patchNet, roomNet, shadowNet, resolveNet), and Blackwell ISA ops:
  - ld.global.nc.v4.f32 / st.global.cs.v4.f32
  - tex.level.2d.v4.f32.f32 / tex.grad.2d.v4.f32.f32
  - fma.rn.f32 / rcp.approx.ftz.f32 / rsqrt.approx.ftz.f32 / ex2.approx.ftz.f32 / lg2.approx.ftz.f32
  - cvt.rn.f16x2.f32 / fma.rn.f16x2 / mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
  - atom.global.min.u64 / vote.ballot.sync.b32 / shfl.sync.bfly.b32 / bar.sync
"""
import math, struct


def f32_hex(val: float) -> str:
    """Encode Python float as exact PTX IEEE-754 single-precision hex literal (0fXXXXXXXX)."""
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    return f"0f{bits:08X}"


class PtxFunc:
    """Builds a single PTX .entry or .func with clean register declarations and labels."""

    def __init__(self, name, params, is_entry=True, ret_type=None,
                 maxntid=None, minctasm=None, maxnreg=None):
        self.name = name
        self.params = params          # list of (ptx_type, param_name)
        self.is_entry = is_entry
        self.ret_type = ret_type      # None or (ptx_type, ret_name)
        self.maxntid = maxntid        # tuple (x, y, z) or int
        self.minctasm = minctasm
        self.maxnreg = maxnreg
        self.lines = []
        self.shared_decls = []
        self.local_decls = []
        self._counts = {"f": 0, "r": 0, "rd": 0, "p": 0, "h": 0}
        self._lbl_id = 0

    # --- Register allocators ---
    def f(self, init=None):
        reg = f"%f{self._counts['f']}"
        self._counts["f"] += 1
        if init is not None:
            if isinstance(init, str) and init.startswith("%"):
                self.op(f"mov.f32 {reg}, {init};")
            else:
                self.op(f"mov.f32 {reg}, {f32_hex(init)};")
        return reg

    def f2(self, a=None, b=None):
        return (self.f(a), self.f(b))

    def f3(self, a=None, b=None, c=None):
        return (self.f(a), self.f(b), self.f(c))

    def f4(self, a=None, b=None, c=None, d=None):
        return (self.f(a), self.f(b), self.f(c), self.f(d))

    def r(self, init=None):
        reg = f"%r{self._counts['r']}"
        self._counts["r"] += 1
        if init is not None:
            if isinstance(init, str) and init.startswith("%"):
                self.op(f"mov.b32 {reg}, {init};")
            else:
                self.op(f"mov.u32 {reg}, {int(init) & 0xFFFFFFFF};")
        return reg

    def rd(self, init=None):
        reg = f"%rd{self._counts['rd']}"
        self._counts["rd"] += 1
        if init is not None:
            if isinstance(init, str) and init.startswith("%"):
                self.op(f"mov.b64 {reg}, {init};")
            else:
                self.op(f"mov.u64 {reg}, {int(init) & 0xFFFFFFFFFFFFFFFF};")
        return reg

    def p(self):
        reg = f"%p{self._counts['p']}"
        self._counts["p"] += 1
        return reg

    def h(self):
        reg = f"%h{self._counts['h']}"
        self._counts["h"] += 1
        return reg

    def lbl(self, prefix="L"):
        self._lbl_id += 1
        return f"{prefix}_{self._lbl_id}"

    # --- Raw emission ---
    def op(self, text):
        self.lines.append("    " + text)

    def comment(self, text):
        self.lines.append(f"    // {text}")

    def label(self, name):
        self.lines.append(f"{name}:")

    def shared(self, decl):
        self.shared_decls.append("    .shared " + decl)

    def local(self, decl):
        self.local_decls.append("    .local " + decl)

    # --- Memory helpers ---
    def ld_param_u64(self, pname):
        d = self.rd()
        self.op(f"ld.param.u64 {d}, [{pname}];")
        return d

    def ld_param_u32(self, pname):
        d = self.r()
        self.op(f"ld.param.u32 {d}, [{pname}];")
        return d

    def ld_ctx_u64(self, ctx, off):
        d = self.rd()
        self.op(f"ld.global.nc.u64 {d}, [{ctx}+{off}];")
        return d

    def ld_ctx_u32(self, ctx, off):
        d = self.r()
        self.op(f"ld.global.nc.u32 {d}, [{ctx}+{off}];")
        return d

    def ld_nc_f32(self, ptr, off=0):
        d = self.f()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.nc.f32 {d}, [{ptr}{o}];")
        return d

    def ld_nc_u32(self, ptr, off=0):
        d = self.r()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.nc.u32 {d}, [{ptr}{o}];")
        return d

    def ld_nc_v2_f32(self, ptr, off=0):
        a, b = self.f2()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.nc.v2.f32 {{{a}, {b}}}, [{ptr}{o}];")
        return (a, b)

    def ld_nc_v4_f32(self, ptr, off=0):
        a, b, c, d = self.f4()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.nc.v4.f32 {{{a}, {b}, {c}, {d}}}, [{ptr}{o}];")
        return (a, b, c, d)

    def ld_nc_v4_u32(self, ptr, off=0):
        a, b, c, d = self.r(), self.r(), self.r(), self.r()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.nc.v4.u32 {{{a}, {b}, {c}, {d}}}, [{ptr}{o}];")
        return (a, b, c, d)

    def ld_v4_f32(self, ptr, off=0):
        a, b, c, d = self.f4()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{ptr}{o}];")
        return (a, b, c, d)

    def ld_v2_u32(self, ptr, off=0):
        a, b = self.r(), self.r()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.v2.u32 {{{a}, {b}}}, [{ptr}{o}];")
        return (a, b)

    def ld_nc_v2_u32(self, ptr, off=0):
        a, b = self.r(), self.r()
        o = f"+{off}" if off else ""
        self.op(f"ld.global.nc.v2.u32 {{{a}, {b}}}, [{ptr}{o}];")
        return (a, b)

    def st_v4_f32(self, ptr, v, off=0, cs=False):
        o = f"+{off}" if off else ""
        qual = ".cs" if cs else ""
        self.op(f"st.global{qual}.v4.f32 [{ptr}{o}], {{{v[0]}, {v[1]}, {v[2]}, {v[3]}}};")

    def st_v2_u32(self, ptr, a, b, off=0, cs=False):
        o = f"+{off}" if off else ""
        qual = ".cs" if cs else ""
        self.op(f"st.global{qual}.v2.u32 [{ptr}{o}], {{{a}, {b}}};")

    def ld_half4(self, ptr, off=0, nc=True):
        """Load 4x FP16 (8 bytes) as 2x u32 -> unpack to 4x FP32."""
        w0, w1 = self.ld_nc_v2_u32(ptr, off) if nc else self.ld_v2_u32(ptr, off)
        x, y = self.unpack_f16x2(w0)
        z, w = self.unpack_f16x2(w1)
        return (x, y, z, w)

    def st_half4(self, ptr, v, off=0, cs=False):
        """Pack 4x FP32 -> 2x u32 (8 bytes) and store."""
        w0 = self.pack_f16x2(v[0], v[1])
        w1 = self.pack_f16x2(v[2], v[3])
        self.st_v2_u32(ptr, w0, w1, off, cs=cs)

    def pack_f16x2(self, a, b):
        """Pack (a -> low f16, b -> high f16) into b32 matching WGSL pack2x16float(vec2f(a,b))."""
        d = self.r()
        # NOTE: PTX cvt.rn.f16x2.f32 d, src_hi, src_lo -> low16=src_lo, high16=src_hi!
        self.op(f"cvt.rn.f16x2.f32 {d}, {b}, {a};")
        return d

    def unpack_f16x2(self, w):
        """Unpack b32 -> (low f16 as f32, high f16 as f32) matching WGSL unpack2x16float(w)."""
        h0, h1 = self.h(), self.h()
        f0, f1 = self.f2()
        self.op(f"mov.b32 {{{h0}, {h1}}}, {w};")
        self.op(f"cvt.f32.f16 {f0}, {h0};")
        self.op(f"cvt.f32.f16 {f1}, {h1};")
        return (f0, f1)

    def pack_4x8unorm(self, v4):
        """Pack 4 floats in [0,1] -> u32 RGBA8 (v[0] in bits 0..7, v[3] in bits 24..31)."""
        out = self.r(0)
        for i in range(4):
            c = self.clamp01(v4[i])
            sc = self.mul_c(c, 255.0)
            u = self.r()
            self.op(f"cvt.rni.u32.f32 {u}, {sc};")
            if i == 0:
                self.op(f"mov.b32 {out}, {u};")
            else:
                self.op(f"shl.b32 {u}, {u}, {i * 8};")
                self.op(f"or.b32 {out}, {out}, {u};")
        return out

    def unpack_4x8unorm(self, w):
        """Unpack u32 RGBA8 -> 4 floats in [0, 1]."""
        res = []
        inv255 = f32_hex(1.0 / 255.0)
        for i in range(4):
            t = self.r()
            if i == 0:
                self.op(f"and.b32 {t}, {w}, 255;")
            else:
                self.op(f"bfe.u32 {t}, {w}, {i * 8}, 8;")
            fv = self.f()
            self.op(f"cvt.rn.f32.u32 {fv}, {t};")
            self.op(f"mul.f32 {fv}, {fv}, {inv255};")
            res.append(fv)
        return tuple(res)

    # --- Pointer arithmetic ---
    def ptr_idx(self, base, idx_u32, stride):
        off = self.rd()
        out = self.rd()
        self.op(f"mul.wide.u32 {off}, {idx_u32}, {stride};")
        self.op(f"add.u64 {out}, {base}, {off};")
        return out

    # --- Scalar FP32 arithmetic ---
    def add(self, a, b):
        d = self.f(); self.op(f"add.f32 {d}, {a}, {b};"); return d

    def add_c(self, a, c):
        d = self.f(); self.op(f"add.f32 {d}, {a}, {f32_hex(c)};"); return d

    def sub(self, a, b):
        d = self.f(); self.op(f"sub.f32 {d}, {a}, {b};"); return d

    def sub_c(self, a, c):
        d = self.f(); self.op(f"sub.f32 {d}, {a}, {f32_hex(c)};"); return d

    def c_sub(self, c, a):
        d = self.f(); self.op(f"sub.f32 {d}, {f32_hex(c)}, {a};"); return d

    def mul(self, a, b):
        d = self.f(); self.op(f"mul.f32 {d}, {a}, {b};"); return d

    def mul_c(self, a, c):
        d = self.f(); self.op(f"mul.f32 {d}, {a}, {f32_hex(c)};"); return d

    def fma(self, a, b, c):
        d = self.f(); self.op(f"fma.rn.f32 {d}, {a}, {b}, {c};"); return d

    def fma_c(self, a, c_mul, b_add):
        d = self.f(); self.op(f"fma.rn.f32 {d}, {a}, {f32_hex(c_mul)}, {b_add};"); return d

    def fma_cc(self, a, c_mul, c_add):
        d = self.f(); self.op(f"fma.rn.f32 {d}, {a}, {f32_hex(c_mul)}, {f32_hex(c_add)};"); return d

    def neg(self, a):
        d = self.f(); self.op(f"neg.f32 {d}, {a};"); return d

    def absf(self, a):
        d = self.f(); self.op(f"abs.f32 {d}, {a};"); return d

    def minf(self, a, b):
        d = self.f(); self.op(f"min.f32 {d}, {a}, {b};"); return d

    def minf_c(self, a, c):
        d = self.f(); self.op(f"min.f32 {d}, {a}, {f32_hex(c)};"); return d

    def maxf(self, a, b):
        d = self.f(); self.op(f"max.f32 {d}, {a}, {b};"); return d

    def maxf_c(self, a, c):
        d = self.f(); self.op(f"max.f32 {d}, {a}, {f32_hex(c)};"); return d

    def clamp(self, x, lo, hi):
        t = self.maxf_c(x, lo) if not isinstance(lo, str) else self.maxf(x, lo)
        return self.minf_c(t, hi) if not isinstance(hi, str) else self.minf(t, hi)

    def clamp01(self, x):
        return self.clamp(x, 0.0, 1.0)

    def rcp(self, a):
        d = self.f(); self.op(f"rcp.approx.ftz.f32 {d}, {a};"); return d

    def div(self, a, b):
        d = self.f(); self.op(f"div.approx.ftz.f32 {d}, {a}, {b};"); return d

    def rsqrt(self, a):
        d = self.f(); self.op(f"rsqrt.approx.ftz.f32 {d}, {a};"); return d

    def sqrt(self, a):
        d = self.f(); self.op(f"sqrt.approx.ftz.f32 {d}, {a};"); return d

    def exp(self, a):
        """Fast Blackwell SFU exp(x) = ex2(x * log2(e))."""
        t = self.mul_c(a, 1.4426950408889634)
        d = self.f(); self.op(f"ex2.approx.ftz.f32 {d}, {t};"); return d

    def log2(self, a):
        d = self.f(); self.op(f"lg2.approx.ftz.f32 {d}, {a};"); return d

    def powf(self, base, exponent):
        """Fast pow(max(base, 1e-12), exponent) = ex2(lg2(base) * exponent)."""
        b = self.maxf_c(base, 1e-12)
        lg = self.log2(b)
        pr = self.mul_c(lg, exponent) if not isinstance(exponent, str) else self.mul(lg, exponent)
        d = self.f(); self.op(f"ex2.approx.ftz.f32 {d}, {pr};"); return d

    def sinf(self, a):
        d = self.f(); self.op(f"sin.approx.ftz.f32 {d}, {a};"); return d

    def cosf(self, a):
        d = self.f(); self.op(f"cos.approx.ftz.f32 {d}, {a};"); return d

    def floorf(self, a):
        d = self.f(); self.op(f"cvt.rmi.f32.f32 {d}, {a};"); return d

    def roundf(self, a):
        d = self.f(); self.op(f"cvt.rni.f32.f32 {d}, {a};"); return d

    def fract(self, a):
        fl = self.floorf(a)
        return self.sub(a, fl)

    def mix(self, a, b, t):
        """a + t * (b - a)."""
        diff = self.sub(b, a)
        return self.fma(t, diff, a)

    def smoothstep(self, edge0, edge1, x):
        """Exact smoothstep(edge0, edge1, x) with constant or register edges."""
        if not isinstance(edge0, str) and not isinstance(edge1, str):
            inv = 1.0 / (edge1 - edge0)
            t = self.clamp01(self.fma_cc(x, inv, -edge0 * inv))
        else:
            e0 = self.f(edge0) if not isinstance(edge0, str) else edge0
            e1 = self.f(edge1) if not isinstance(edge1, str) else edge1
            t = self.clamp01(self.div(self.sub(x, e0), self.sub(e1, e0)))
        t2 = self.mul(t, t)
        k = self.fma_cc(t, -2.0, 3.0)
        return self.mul(t2, k)

    def selp(self, a, b, pred):
        d = self.f(); self.op(f"selp.f32 {d}, {a}, {b}, {pred};"); return d

    def selp_u32(self, a, b, pred):
        d = self.r(); self.op(f"selp.b32 {d}, {a}, {b}, {pred};"); return d

    def sigmoid(self, x):
        nx = self.neg(x)
        ex = self.exp(nx)
        return self.rcp(self.add_c(ex, 1.0))

    def tanh_fast(self, x):
        """tanh(x) = 1 - 2 / (exp(2x) + 1) with safe clamping."""
        xc = self.clamp(x, -15.0, 15.0)
        e2 = self.exp(self.mul_c(xc, 2.0))
        inv = self.rcp(self.add_c(e2, 1.0))
        return self.fma_cc(inv, -2.0, 1.0)

    def silu(self, x):
        xc = self.clamp(x, -20.0, 20.0)
        return self.mul(xc, self.sigmoid(xc))

    def gelu(self, x):
        xc = self.clamp(x, -12.0, 12.0)
        x2 = self.mul(xc, xc)
        x3 = self.mul(x2, xc)
        inner = self.mul_c(self.fma_c(x3, 0.044715, xc), 0.7978845608)
        th = self.tanh_fast(inner)
        return self.mul(self.mul_c(xc, 0.5), self.add_c(th, 1.0))

    # --- Vec3 helpers ---
    def v3_add(self, a, b): return (self.add(a[0], b[0]), self.add(a[1], b[1]), self.add(a[2], b[2]))
    def v3_sub(self, a, b): return (self.sub(a[0], b[0]), self.sub(a[1], b[1]), self.sub(a[2], b[2]))
    def v3_mul(self, a, b): return (self.mul(a[0], b[0]), self.mul(a[1], b[1]), self.mul(a[2], b[2]))
    def v3_scale(self, a, s):
        if isinstance(s, str): return (self.mul(a[0], s), self.mul(a[1], s), self.mul(a[2], s))
        return (self.mul_c(a[0], s), self.mul_c(a[1], s), self.mul_c(a[2], s))
    def v3_fma(self, a, s, b):
        if isinstance(s, str): return (self.fma(a[0], s, b[0]), self.fma(a[1], s, b[1]), self.fma(a[2], s, b[2]))
        return (self.fma_c(a[0], s, b[0]), self.fma_c(a[1], s, b[1]), self.fma_c(a[2], s, b[2]))
    def v3_mix(self, a, b, t): return (self.mix(a[0], b[0], t), self.mix(a[1], b[1], t), self.mix(a[2], b[2], t))
    def v3_min(self, a, b): return (self.minf(a[0], b[0]), self.minf(a[1], b[1]), self.minf(a[2], b[2]))
    def v3_max(self, a, b): return (self.maxf(a[0], b[0]), self.maxf(a[1], b[1]), self.maxf(a[2], b[2]))
    def v3_clamp01(self, a): return (self.clamp01(a[0]), self.clamp01(a[1]), self.clamp01(a[2]))
    def v3_selp(self, a, b, p): return (self.selp(a[0], b[0], p), self.selp(a[1], b[1], p), self.selp(a[2], b[2], p))

    def v3_dot(self, a, b):
        t = self.mul(a[0], b[0])
        t = self.fma(a[1], b[1], t)
        return self.fma(a[2], b[2], t)

    def v3_cross(self, a, b):
        # cx = a1*b2 - a2*b1, cy = a2*b0 - a0*b2, cz = a0*b1 - a1*b0
        cx = self.fma(a[1], b[2], self.neg(self.mul(a[2], b[1])))
        cy = self.fma(a[2], b[0], self.neg(self.mul(a[0], b[2])))
        cz = self.fma(a[0], b[1], self.neg(self.mul(a[1], b[0])))
        return (cx, cy, cz)

    def v3_norm(self, a, eps=1e-12):
        d2 = self.v3_dot(a, a)
        inv = self.rsqrt(self.maxf_c(d2, eps))
        return self.v3_scale(a, inv)

    def lum(self, rgb):
        t = self.mul_c(rgb[0], 0.2126)
        t = self.fma_c(rgb[1], 0.7152, t)
        return self.fma_c(rgb[2], 0.0722, t)

    # --- Matrix transforms (column-major 4x4 stored as 4 float4s at ptr+0,16,32,48) ---
    def ld_mat4(self, ptr, off=0):
        c0 = self.ld_nc_v4_f32(ptr, off + 0)
        c1 = self.ld_nc_v4_f32(ptr, off + 16)
        c2 = self.ld_nc_v4_f32(ptr, off + 32)
        c3 = self.ld_nc_v4_f32(ptr, off + 48)
        return (c0, c1, c2, c3)

    def mat4_mul_pt4(self, m, x, y, z):
        """m * vec4(x, y, z, 1) -> (ox, oy, oz, ow)."""
        c0, c1, c2, c3 = m
        res = []
        for k in range(4):
            t = self.fma(c0[k], x, c3[k])
            t = self.fma(c1[k], y, t)
            t = self.fma(c2[k], z, t)
            res.append(t)
        return tuple(res)

    def mat4_mul_pt3(self, m, x, y, z):
        c0, c1, c2, c3 = m
        res = []
        for k in range(3):
            t = self.fma(c0[k], x, c3[k])
            t = self.fma(c1[k], y, t)
            t = self.fma(c2[k], z, t)
            res.append(t)
        return tuple(res)

    def mat4_mul_dir3(self, m, x, y, z):
        c0, c1, c2, _ = m
        res = []
        for k in range(3):
            t = self.mul(c0[k], x)
            t = self.fma(c1[k], y, t)
            t = self.fma(c2[k], z, t)
            res.append(t)
        return tuple(res)

    # --- Octahedral Normal Pack/Unpack (exact match to range.wgsl) ---
    def pack_normal(self, n):
        nx, ny, nz = n
        ax, ay, az = self.absf(nx), self.absf(ny), self.absf(nz)
        inv = self.rcp(self.add(self.add(ax, ay), az))
        ox = self.mul(nx, inv)
        oy = self.mul(ny, inv)
        p_neg = self.p()
        self.op(f"setp.lt.f32 {p_neg}, {nz}, {f32_hex(0.0)};")
        # foldOct: (1 - abs(oy)) * sign(ox), (1 - abs(ox)) * sign(oy)
        px = self.p(); py = self.p()
        self.op(f"setp.ge.f32 {px}, {ox}, {f32_hex(0.0)};")
        self.op(f"setp.ge.f32 {py}, {oy}, {f32_hex(0.0)};")
        sx = self.selp(self.f(1.0), self.f(-1.0), px)
        sy = self.selp(self.f(1.0), self.f(-1.0), py)
        fx = self.mul(self.c_sub(1.0, self.absf(oy)), sx)
        fy = self.mul(self.c_sub(1.0, self.absf(ox)), sy)
        return (self.selp(fx, ox, p_neg), self.selp(fy, oy, p_neg))

    def unpack_normal(self, oxy):
        ox, oy = oxy
        ax, ay = self.absf(ox), self.absf(oy)
        z = self.sub(self.c_sub(1.0, ax), ay)
        p_neg = self.p()
        self.op(f"setp.lt.f32 {p_neg}, {z}, {f32_hex(0.0)};")
        px = self.p(); py = self.p()
        self.op(f"setp.ge.f32 {px}, {ox}, {f32_hex(0.0)};")
        self.op(f"setp.ge.f32 {py}, {oy}, {f32_hex(0.0)};")
        sx = self.selp(self.f(1.0), self.f(-1.0), px)
        sy = self.selp(self.f(1.0), self.f(-1.0), py)
        fx = self.mul(self.c_sub(1.0, ay), sx)
        fy = self.mul(self.c_sub(1.0, ax), sy)
        rx = self.selp(fx, ox, p_neg)
        ry = self.selp(fy, oy, p_neg)
        return self.v3_norm((rx, ry, z))

    # --- PCG Hash random01(u32) -> f32 (exact match to transport.wgsl) ---
    def random01(self, x_reg):
        h = self.r()
        s = self.r()
        t = self.r()
        self.op(f"mad.lo.u32 {h}, {x_reg}, 747796405, 2891336453;")
        self.op(f"shr.u32 {s}, {h}, 28;")
        self.op(f"add.u32 {s}, {s}, 4;")
        self.op(f"shr.u32 {t}, {h}, {s};")
        self.op(f"xor.b32 {h}, {t}, {h};")
        self.op(f"mul.lo.u32 {h}, {h}, 277803737;")
        self.op(f"shr.u32 {t}, {h}, 22;")
        self.op(f"xor.b32 {h}, {t}, {h};")
        fv = self.f()
        self.op(f"cvt.rn.f32.u32 {fv}, {h};")
        return self.mul_c(fv, 2.32830644e-10)

    # --- Exact Baked MLP Emitter directly in PTX FMA instructions ---
    def emit_baked_mlp(self, model: dict, inputs: list):
        """Emit an exact 2-hidden-layer ReLU MLP with all weights baked as PTX constants.
        Zero global/constant memory loads; 100% pure Blackwell FMA instructions!"""
        a = len(model["inputs"][0])
        b = len(model["outputs"][0])
        hidden = model.get("hidden") or [16, 8]
        sizes = [a, hidden[0], hidden[1], b]
        weights = model["weights"]
        cur = list(inputs[:a])
        offset = 0
        for layer_idx in range(3):
            n_in = sizes[layer_idx]
            n_out = sizes[layer_idx + 1]
            nxt = []
            for y in range(n_out):
                bias = weights[offset + n_in * n_out + y]
                acc = self.f(bias)
                for x in range(n_in):
                    w = weights[offset + y * n_in + x]
                    if w != 0.0:
                        self.op(f"fma.rn.f32 {acc}, {cur[x]}, {f32_hex(w)}, {acc};")
                if layer_idx < 2:
                    self.op(f"max.f32 {acc}, {acc}, {f32_hex(0.0)};")
                nxt.append(acc)
            offset += (n_in + 1) * n_out
            cur = nxt
        assert offset == len(weights), f"MLP weight count mismatch: {offset} != {len(weights)}"
        if b == 2 or model.get("gates"):
            return [self.sigmoid(v) for v in cur]
        else:
            # 4-way softmax
            m01 = self.maxf(cur[0], cur[1])
            m23 = self.maxf(cur[2], cur[3])
            mx = self.maxf(m01, m23)
            ex = [self.exp(self.sub(v, mx)) for v in cur]
            s = self.add(self.add(ex[0], ex[1]), self.add(ex[2], ex[3]))
            inv = self.rcp(s)
            return [self.mul(e, inv) for e in ex]

    # --- Hardware Bindless Texture Ops ---
    def tex_level_2d(self, tex_u64, u, v, lod):
        r, g, b, a = self.f4()
        self.op(f"tex.level.2d.v4.f32.f32 {{{r}, {g}, {b}, {a}}}, [{tex_u64}, {{{u}, {v}}}], {lod};")
        return (r, g, b, a)

    def tex_grad_2d(self, tex_u64, u, v, dudx, dvdx, dudy, dvdy):
        r, g, b, a = self.f4()
        self.op(f"tex.grad.2d.v4.f32.f32 {{{r}, {g}, {b}, {a}}}, [{tex_u64}, {{{u}, {v}}}], {{{dudx}, {dvdx}}}, {{{dudy}, {dvdy}}};")
        return (r, g, b, a)

    # --- Emit full PTX function text ---
    def build(self):
        out = []
        if self.is_entry:
            pstr = ",\n    ".join(f".param {t} {n}" for t, n in self.params)
            out.append(f".visible .entry {self.name}(\n    {pstr}\n)")
            if self.maxntid is not None:
                if isinstance(self.maxntid, tuple):
                    out.append(f".maxntid {', '.join(str(x) for x in self.maxntid)}")
                else:
                    out.append(f".maxntid {self.maxntid}, 1, 1")
            if self.minctasm is not None:
                out.append(f".minnctapersm {self.minctasm}")
            if self.maxnreg is not None:
                out.append(f".maxnreg {self.maxnreg}")
        else:
            pstr = ", ".join(f".param {t} {n}" for t, n in self.params)
            if self.ret_type:
                out.append(f".func (.param {self.ret_type[0]} {self.ret_type[1]}) {self.name}({pstr})")
            else:
                out.append(f".func {self.name}({pstr})")
        out.append("{")
        if self._counts["p"]:  out.append(f"    .reg .pred %p<{self._counts['p']}>;")
        if self._counts["r"]:  out.append(f"    .reg .b32  %r<{self._counts['r']}>;")
        if self._counts["rd"]: out.append(f"    .reg .b64  %rd<{self._counts['rd']}>;")
        if self._counts["f"]:  out.append(f"    .reg .f32  %f<{self._counts['f']}>;")
        if self._counts["h"]:  out.append(f"    .reg .b16  %h<{self._counts['h']}>;")
        out.extend(self.shared_decls)
        out.extend(self.local_decls)
        out.extend(self.lines)
        out.append("}")
        return "\n".join(out)


class PtxModule:
    def __init__(self, target="sm_121", version="8.8"):
        self.target = target
        self.version = version
        self.globals = []
        self.funcs = []

    def add_global(self, decl):
        self.globals.append(decl)

    def add_func(self, fn: PtxFunc):
        self.funcs.append(fn)
        return fn

    def build(self):
        hdr = [
            f".version {self.version}",
            f".target {self.target}",
            ".address_size 64",
            "",
        ]
        if self.globals:
            hdr.extend(self.globals)
            hdr.append("")
        return "\n".join(hdr) + "\n\n".join(fn.build() for fn in self.funcs) + "\n"

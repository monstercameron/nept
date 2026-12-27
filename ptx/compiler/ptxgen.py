"""PTX back end for the WGSL subset in wgsl.py.

Everything is scalarized. A value is a type plus a flat list of operands,
each a register name or a Python constant, so folding happens as code is
emitted. Calls are inlined except for the names in Options.outline, which
become PTX .func bodies specialized on their constant arguments (one copy of
the BVH walk instead of fifteen).

Conventions for the generated kernels
  uniform buffer   passed by value in the parameter block (constant bank)
  storage buffer   u64 pointer, plus <name>_n when arrayLength is used
  render target    u64 pointer to packed half4 (or f32) rows, <name>_w wide
  sampled texture  u64 texture object <name>_t
Kernel.params lists (name, bytes, kind) in order for the host.
"""
import re
import math
import struct
from wgsl import parse, ALIAS

F32, I32, U32, BOOL, AI, AF = "f32", "i32", "u32", "bool", "ai", "af"
SCALARS = {F32, I32, U32, BOOL, AI, AF}
REG = {F32: "f", I32: "r", U32: "r", BOOL: "p"}


def f32(x):
    try:
        return struct.unpack("<f", struct.pack("<f", x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def bits(x):
    return struct.unpack("<I", struct.pack("<f", f32(x)))[0]


def is_reg(x):
    return isinstance(x, str)


class Val:
    __slots__ = ("t", "c")

    def __init__(self, t, c):
        self.t, self.c = t, list(c)


class RegRef:
    """Assignable function variable, or part of one."""
    __slots__ = ("t", "regs")

    def __init__(self, t, regs):
        self.t, self.regs = t, regs


class DynRef:
    """Element of a register array chosen at run time."""
    __slots__ = ("t", "options", "index")

    def __init__(self, t, options, index):
        self.t, self.options, self.index = t, options, index


class MemRef:
    __slots__ = ("t", "space", "base", "off", "ro")

    def __init__(self, t, space, base, off=0, ro=False):
        self.t, self.space, self.base, self.off, self.ro = t, space, base, off, ro


class Texture:
    __slots__ = ("name", "kind")

    def __init__(self, name, kind):
        self.name, self.kind = name, kind


class Options:
    def __init__(self, **kw):
        self.outline = {"rangeHit", "blockedBy"}
        self.budget = 6000  # syntax nodes after unrolling one loop
        self.max_trip = 64
        self.ftz = ".ftz"
        self.saturate = True
        self.fine = False  # derivative flavour
        self.overrides = {}
        self.formats = {}  # texture binding -> 'half4' | 'f32' | 'sampled'
        self.hooks = {}  # function name -> callable(gen, args) replacing the body
        self.__dict__.update(kw)


class Module:
    def __init__(self, text, options=None):
        self.opt = options or Options()
        self.structs, self.fns, self.globals, self.consts = {}, {}, {}, {}
        self.order = []
        for d in parse(text):
            self.add(d)

    def extend(self, text):
        for d in parse(text):
            self.add(d)

    def add(self, d):
        if d[0] == "struct":
            self.structs[d[1]] = d[2]
        elif d[0] == "fn":
            self.fns[d[1]] = d
        elif d[0] == "global":
            self.globals[d[1]] = d
        else:
            self.consts[d[1]] = d

    # -- types and memory layout ----------------------------------------
    def resolve(self, t):
        if t is None or isinstance(t, str):
            return t
        if t[0] == "named":
            return ("struct", t[1])
        if t[0] == "array":
            n = t[2]
            if n is not None and not isinstance(n, int):
                n = int(self.const_eval(n))
            return ("array", self.resolve(t[1]) if t[1] else None, n)
        if t[0] == "atomic":
            return ("atomic", t[1])
        if t[0] == "ptr":
            return ("ptr", t[1], self.resolve(t[2]))
        return t

    def const_eval(self, e):
        g = Gen(self, "const")
        v = g.rv(e)
        if any(is_reg(c) for c in v.c):
            raise ValueError("not a constant")
        return v.c[0]

    def fields(self, t):
        return [(n, self.resolve(ft)) for n, ft, _ in self.structs[t[1]]]

    def align(self, t):
        if isinstance(t, str) or t[0] == "atomic":
            return 4
        if t[0] == "vec":
            return 8 if t[1] == 2 else 16
        if t[0] == "mat":
            return 8 if t[2] == 2 else 16
        if t[0] == "array":
            return self.align(t[1])
        return max(self.align(ft) for _, ft in self.fields(t))

    def size(self, t):
        if isinstance(t, str) or t[0] == "atomic":
            return 4
        if t[0] == "vec":
            return 4 * t[1]
        if t[0] == "mat":
            return t[1] * (8 if t[2] == 2 else 16)
        if t[0] == "array":
            return self.stride(t[1]) * (t[2] or 0)
        end = 0
        for _, ft in self.fields(t):
            a = self.align(ft)
            end = (end + a - 1) // a * a + self.size(ft)
        a = self.align(t)
        return (end + a - 1) // a * a

    def stride(self, el):
        a = self.align(el)
        return (self.size(el) + a - 1) // a * a

    def field_offset(self, t, name):
        end = 0
        for n, ft in self.fields(t):
            a = self.align(ft)
            end = (end + a - 1) // a * a
            if n == name:
                return end, ft
            end += self.size(ft)
        raise KeyError(name)

    def flat(self, t, base=0):
        """Scalars of a type with their byte offsets."""
        if isinstance(t, str):
            return [(t, base)]
        if t[0] == "atomic":
            return [(t[1], base)]
        if t[0] == "vec":
            return [(t[2], base + 4 * i) for i in range(t[1])]
        if t[0] == "mat":
            col = 8 if t[2] == 2 else 16
            return [(F32, base + col * c + 4 * r) for c in range(t[1]) for r in range(t[2])]
        if t[0] == "array":
            s = self.stride(t[1])
            return [x for i in range(t[2]) for x in self.flat(t[1], base + s * i)]
        out = []
        for n, _ in self.fields(t):
            off, ft = self.field_offset(t, n)
            out += self.flat(ft, base + off)
        return out

    def ncomp(self, t):
        return len(self.flat(t))


def saturate(lines):
    """Clamps to 0..1 as the free modifier of the operation before them."""
    name = re.compile(r"%f\d+")
    uses = {}
    for x in lines:
        for r in name.findall(x):
            uses[r] = uses.get(r, 0) + 1
    low, made, out = {}, {}, []
    for i, x in enumerate(lines):
        m = re.fullmatch(r"\t(max|min)((?:\.ftz)?)\.f32 (%f\d+), (%f\d+), 0f(00000000|3F800000);", x)
        if m and m[1] == "max" and m[5] == "00000000":
            low[m[3]] = (i, m[4])
        if m and m[1] == "min" and m[5] == "3F800000" and m[4] in low and uses[m[4]] == 2:
            at, source = low[m[4]]
            d = made.get(source)
            plain = d is not None and re.fullmatch(r"\t(add|sub|mul|fma\.rn)(\.ftz)?\.f32 .*", out[d] or "")
            if uses[source] == 2 and plain:
                # Its only reader is this clamp, so the operation itself saturates.
                out[d] = out[d].replace(".f32 " + source + ",", ".sat.f32 " + m[3] + ",", 1)
                made[m[3]] = None
                out[at] = None
                out.append(None)
            else:
                out[at] = None
                out.append(f"\tadd{m[2]}.sat.f32 {m[3]}, {source}, 0f80000000;")
            continue
        m = re.match(r"\t[a-z][\w.]* (%f\d+), ", x)
        if m:
            made[m[1]] = None if m[1] in made else i
        out.append(x)
    return [x for x in out if x is not None]


class Kernel:
    def __init__(self, name, text, params, block, grid):
        self.name, self.text, self.params, self.block, self.grid = name, text, params, block, grid


class Gen:
    """Emits one kernel or outlined function."""

    def __init__(self, mod, name):
        self.m, self.opt, self.name = mod, mod.opt, name
        self.lines, self.prologue = [], []
        self.count = dict(f=0, r=0, rd=0, p=0, h=0)
        self.labels = 0
        self.scopes = [{}]
        self.params = {}  # name -> (bytes, kind, ptx type)
        self.resources = {}
        self.tables = {}
        self.shared = {}
        self.bias = {}
        self.funcs = {}  # outlined name -> (text, [resource names])
        self.ret = None
        self.loops = []
        self.fn_exit = None
        self.outlined = False
        self.quad = None
        self.discard_label = None
        self.depth = 0

    # -- low level -------------------------------------------------------
    def reg(self, kind):
        k = REG.get(kind, kind)
        self.count[k] += 1
        return f"%{k}{self.count[k]}"

    def op(self, text):
        self.lines.append("\t" + text + ";")

    def finished(self):
        return saturate(self.lines) if self.opt.saturate else self.lines

    def label(self, name="L"):
        self.labels += 1
        return f"${name}_{self.labels}"

    def place(self, label):
        self.lines.append(label + ":")

    def imm(self, x, t):
        if is_reg(x):
            return x
        if t == F32:
            return "0f%08X" % bits(x)
        if t == BOOL:
            return "1" if x else "0"
        return str(int(x) & 0xFFFFFFFF) if t == U32 else str(int(x))

    def emit(self, op, t, *a, at=None):
        d = self.reg(t)
        at = at or t
        self.op(f"{op} {d}, " + ", ".join(self.imm(x, at) for x in a))
        return d

    def as_reg(self, x, t):
        if is_reg(x):
            return x
        d = self.reg(t)
        if t == BOOL:
            self.op(f"setp.{'eq' if x else 'ne'}.u32 {d}, 0, 0")
        else:
            self.op(f"mov.b32 {d}, {self.imm(x, t)}" if t != F32 else f"mov.f32 {d}, {self.imm(x, t)}")
        return d

    def move(self, d, x, t):
        if d == x:
            return
        if t == BOOL:
            if is_reg(x):
                self.op(f"mov.pred {d}, {x}")
            else:
                self.op(f"setp.{'eq' if x else 'ne'}.u32 {d}, 0, 0")
        elif t == F32:
            self.op(f"mov.f32 {d}, {self.imm(x, t)}")
        else:
            self.op(f"mov.b32 {d}, {self.imm(x, t)}")

    def copy(self, x, t):
        if not is_reg(x):
            return x
        d = self.reg(t)
        self.move(d, x, t)
        return d

    # -- scalar arithmetic ----------------------------------------------
    def fold(self, t, x):
        if t == F32:
            return f32(x)
        if t == U32:
            return int(x) & 0xFFFFFFFF
        if t == I32:
            x = int(x) & 0xFFFFFFFF
            return x - (1 << 32) if x >> 31 else x
        return x

    def add(self, t, a, b):
        if not is_reg(a) and not is_reg(b):
            return self.fold(t, a + b)
        if not is_reg(a):
            a, b = b, a
        if not is_reg(b) and b == 0:
            return a
        return self.emit(f"add{self.opt.ftz}.f32" if t == F32 else "add.s32", t, a, b)

    def sub(self, t, a, b):
        if not is_reg(a) and not is_reg(b):
            return self.fold(t, a - b)
        if not is_reg(b) and b == 0:
            return a
        if not is_reg(b):
            return self.add(t, a, self.fold(t, -b))
        if not is_reg(a) and a == 0:
            return self.neg(t, b)
        return self.emit(f"sub{self.opt.ftz}.f32" if t == F32 else "sub.s32", t, a, b)

    def neg(self, t, a):
        if not is_reg(a):
            return self.fold(t, -a)
        return self.emit(f"neg{self.opt.ftz}.f32" if t == F32 else "neg.s32", t, a)

    def mul(self, t, a, b):
        if not is_reg(a) and not is_reg(b):
            return self.fold(t, a * b)
        if not is_reg(a):
            a, b = b, a
        if not is_reg(b):
            if b == 0:
                return 0.0 if t == F32 else 0
            if b == 1:
                return a
            if b == -1:
                return self.neg(t, a)
            if t == U32 and b & (b - 1) == 0:
                return self.emit("shl.b32", t, a, b.bit_length() - 1)
        return self.emit(f"mul{self.opt.ftz}.f32" if t == F32 else "mul.lo.s32", t, a, b)

    def fma(self, a, b, c):
        if not is_reg(a) or not is_reg(b):
            return self.add(F32, self.mul(F32, a, b), c)
        if not is_reg(c) and c == 0:
            return self.mul(F32, a, b)
        return self.emit(f"fma.rn{self.opt.ftz}.f32", F32, a, b, c)

    def div(self, t, a, b):
        if not is_reg(a) and not is_reg(b):
            if t == F32 or t == AF:
                return self.fold(t, a / b if b else math.copysign(math.inf, a) if a else math.nan)
            q = abs(int(a)) // abs(int(b))
            return self.fold(t, q if (a < 0) == (b < 0) else -q)
        if t == F32:
            if not is_reg(b):
                return self.mul(t, a, f32(1.0 / b))
            if not is_reg(a) and a == 1:
                return self.emit(f"rcp.approx{self.opt.ftz}.f32", t, b)
            if not is_reg(a) and a == 0:
                return 0.0
            return self.emit(f"div.approx{self.opt.ftz}.f32", t, a, b)
        if t == U32 and not is_reg(b) and b & (b - 1) == 0:
            return self.emit("shr.u32", t, a, b.bit_length() - 1) if b > 1 else a
        return self.emit("div.u32" if t == U32 else "div.s32", t, a, b)

    def rem(self, t, a, b):
        if not is_reg(a) and not is_reg(b):
            return self.fold(t, math.fmod(a, b) if t in (F32, AF) else a - b * self.div(t, a, b))
        if t == F32:
            q = self.unary_op("trunc", self.div(t, a, b))
            return self.sub(t, a, self.mul(t, q, b))
        if t == U32 and not is_reg(b) and b & (b - 1) == 0:
            return self.emit("and.b32", t, a, b - 1)
        return self.emit("rem.u32" if t == U32 else "rem.s32", t, a, b)

    def minmax(self, t, a, b, which):
        if not is_reg(a) and not is_reg(b):
            return min(a, b) if which == "min" else max(a, b)
        if not is_reg(a):
            a, b = b, a
        op = f"{which}{self.opt.ftz}.f32" if t == F32 else f"{which}.{'u' if t == U32 else 's'}32"
        return self.emit(op, t, a, b)

    def bitop(self, t, op, a, b):
        if t == BOOL:
            for x, y in ((a, b), (b, a)):
                if not is_reg(x):
                    if op == "&":
                        return y if x else False
                    if op == "|":
                        return True if x else y
                    return self.lnot(y) if x else y
            return self.emit({"&": "and.pred", "|": "or.pred", "^": "xor.pred"}[op], BOOL, a, b)
        if not is_reg(a) and not is_reg(b):
            return self.fold(t, {"&": a & b, "|": a | b, "^": a ^ b}[op])
        if not is_reg(a):
            a, b = b, a
        if not is_reg(b) and b == 0:
            return 0 if op == "&" else a
        return self.emit({"&": "and.b32", "|": "or.b32", "^": "xor.b32"}[op], t, a, b)

    def shift(self, t, op, a, b):
        if not is_reg(a) and not is_reg(b):
            return self.fold(t, a << (b & 31) if op == "<<" else a >> (b & 31))
        if not is_reg(b) and b == 0:
            return a
        name = "shl.b32" if op == "<<" else "shr.u32" if t == U32 else "shr.s32"
        d = self.reg(t)
        self.op(f"{name} {d}, {self.imm(a, t)}, {self.imm(b, U32)}")
        return d

    def lnot(self, a):
        return (not a) if not is_reg(a) else self.emit("not.pred", BOOL, a)

    def compare(self, t, op, a, b):
        if not is_reg(a) and not is_reg(b):
            return {"==": a == b, "!=": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[op]
        if t == BOOL:
            x = self.bitop(BOOL, "^", a, b)
            return x if op == "!=" else self.lnot(x)
        if not is_reg(a):
            a, b = b, a
            op = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}.get(op, op)
        name = {"==": "eq", "!=": "ne", "<": "lt", ">": "gt", "<=": "le", ">=": "ge"}[op]
        d = self.reg(BOOL)
        if t == F32:
            name = "neu" if name == "ne" else name
            self.op(f"setp.{name}{self.opt.ftz}.f32 {d}, {a}, {self.imm(b, t)}")
        else:
            self.op(f"setp.{name}.{'u' if t == U32 else 's'}32 {d}, {a}, {self.imm(b, t)}")
        return d

    def pick(self, t, p, a, b):
        """p ? a : b"""
        if not is_reg(p):
            return a if p else b
        if a == b and type(a) is type(b):
            return a
        if t == BOOL:
            x = self.bitop(BOOL, "&", p, a)
            y = self.bitop(BOOL, "&", self.lnot(p), b)
            return self.bitop(BOOL, "|", x, y)
        d = self.reg(t)
        kind = "f32" if t == F32 else "b32"
        self.op(f"selp.{kind} {d}, {self.imm(a, t)}, {self.imm(b, t)}, {p}")
        return d

    def convert(self, x, a, b):
        """Scalar conversion from type a to type b."""
        if a == b:
            return x
        if not is_reg(x):
            if b == BOOL:
                return x != 0
            if b in (F32, AF):
                return f32(float(x)) if b == F32 else float(x)
            if a in (F32, AF):
                x = int(x) if math.isfinite(x) else 0
                if b == U32:
                    return min(max(x, 0), 0xFFFFFFFF)
            return self.fold(b, int(x))
        if a == BOOL:
            return self.pick(b, x, 1.0 if b == F32 else 1, 0.0 if b == F32 else 0)
        if b == BOOL:
            return self.compare(a, "!=", x, 0.0 if a == F32 else 0)
        if b == F32:
            return self.emit(f"cvt.rn.f32.{'u' if a == U32 else 's'}32", F32, x)
        if a == F32:
            return self.emit(f"cvt.rzi.{'u' if b == U32 else 's'}32.f32", b, x)
        return x

    CONST = {
        "sqrt": lambda x: math.sqrt(x) if x >= 0 else math.nan,
        "rsqrt": lambda x: 1 / math.sqrt(x),
        "sin": math.sin, "cos": math.cos, "floor": math.floor, "ceil": math.ceil, "trunc": math.trunc,
        "round": lambda x: float(round(x)), "exp2": lambda x: 2.0 ** x,
        "log2": lambda x: math.log2(x) if x > 0 else -math.inf, "tanh": math.tanh, "abs": abs,
    }

    def unary_op(self, name, x, t=F32):
        if not is_reg(x):
            r = self.CONST[name](x)
            return f32(float(r)) if t == F32 else r
        z = self.opt.ftz
        if t != F32:
            return self.emit("abs.s32", t, x) if t == I32 else x
        ops = {
            "sqrt": f"sqrt.approx{z}.f32", "rsqrt": f"rsqrt.approx{z}.f32", "sin": f"sin.approx{z}.f32",
            "cos": f"cos.approx{z}.f32", "exp2": f"ex2.approx{z}.f32", "log2": f"lg2.approx{z}.f32",
            "tanh": "tanh.approx.f32", "abs": f"abs{z}.f32", "floor": f"cvt.rmi{z}.f32.f32",
            "ceil": f"cvt.rpi{z}.f32.f32", "round": f"cvt.rni{z}.f32.f32", "trunc": f"cvt.rzi{z}.f32.f32",
        }
        return self.emit(ops[name], F32, x)

    # -- type helpers ----------------------------------------------------
    @staticmethod
    def elem(t):
        if isinstance(t, str):
            return t
        if t[0] == "vec":
            return t[2]
        if t[0] == "mat":
            return F32
        if t[0] == "atomic":
            return t[1]
        return None

    @staticmethod
    def with_elem(t, e):
        return e if isinstance(t, str) else ("vec", t[1], e)

    def cast(self, v, e):
        """Change the element type of an abstract constant value."""
        old = self.elem(v.t)
        if old == e or old is None:
            return v
        if old not in (AI, AF):
            return v
        if isinstance(v.t, tuple) and v.t[0] == "mat":
            return v
        return Val(self.with_elem(v.t, e), [self.convert(x, old, e) for x in v.c])

    def concrete(self, v):
        e = self.elem(v.t)
        if e == AI:
            return self.cast(v, I32)
        if e == AF:
            return self.cast(v, F32)
        return v

    def as_type(self, v, t):
        if isinstance(t, tuple) and t[0] in ("struct", "array", "mat"):
            return Val(t, v.c)
        return self.cast(v, self.elem(t))

    def unify(self, a, b):
        ea, eb = self.elem(a.t), self.elem(b.t)
        if ea != eb:
            if ea in (AI, AF) and eb in (AI, AF):
                a, b = self.cast(a, AF), self.cast(b, AF)
            elif ea in (AI, AF):
                a = self.cast(a, eb)
            elif eb in (AI, AF):
                b = self.cast(b, ea)
            else:
                raise TypeError(f"{a.t} vs {b.t}")
        n = max(len(a.c), len(b.c))
        ca = a.c * n if len(a.c) == 1 else a.c
        cb = b.c * n if len(b.c) == 1 else b.c
        return self.elem(a.t), (a.t if len(a.c) >= len(b.c) else b.t), ca, cb

    # -- resources -------------------------------------------------------
    def param(self, name, size, kind):
        if name not in self.params:
            self.params[name] = (size, kind)
            reg = self.reg("rd" if size == 8 else "r")
            self.resources[name] = reg
            if not self.outlined:
                self.prologue.append(f"\tld.param.{'u64' if size == 8 else 'u32'} {reg}, [{name}];")
        return self.resources[name]

    def global_ref(self, name):
        _, _, t, space, access, at = self.m.globals[name]
        t = self.m.resolve(t)
        if space == "uniform":
            if self.outlined:
                raise NotImplementedError("uniform in outlined function")
            self.params.setdefault("@uniform", (name, self.m.size(t)))
            return MemRef(t, "param", name, 0, True)
        if space == "workgroup":
            self.shared[name] = t
            return MemRef(t, "shared", name)
        if space == "storage":
            ro = access != "read_write"
            return MemRef(t, "global", self.param(name, 8, "buffer"), 0, ro)
        if isinstance(t, str) and t.startswith("sampler"):
            return Texture(name, "sampler")
        return Texture(name, self.opt.formats.get(name, "half4"))

    # -- loads and stores ------------------------------------------------
    def address(self, ref, off):
        base = ref.base
        total = ref.off + off
        return f"[{base}+{total}]" if total else f"[{base}]"

    def load(self, ref):
        if isinstance(ref, Val):
            return ref
        if isinstance(ref, RegRef):
            flat = self.m.flat(ref.t)
            return Val(ref.t, [self.copy(r, t) for r, (t, _) in zip(ref.regs, flat)])
        if isinstance(ref, DynRef):
            flat = self.m.flat(ref.t)
            out = list(ref.options[-1])
            for k in range(len(ref.options) - 2, -1, -1):
                p = self.compare(U32, "==", ref.index, k)
                out = [self.pick(t, p, a, b) for a, b, (t, _) in zip(ref.options[k], out, flat)]
            return Val(ref.t, [self.copy(x, t) for x, (t, _) in zip(out, flat)])
        flat = self.m.flat(ref.t)
        out, i = [], 0
        space = ref.space + (".nc" if ref.ro and ref.space == "global" else "")
        while i < len(flat):
            width = 1
            if ref.space in ("global", "shared"):
                for w in (4, 2):
                    if i + w <= len(flat) and all(
                        flat[i + k][1] == flat[i][1] + 4 * k for k in range(w)
                    ) and (ref.off + flat[i][1]) % (4 * w) == 0 and self.m.align(ref.t) >= 4 * w:
                        width = w
                        break
            regs = [self.reg(flat[i + k][0]) for k in range(width)]
            where = self.address(ref, flat[i][1])
            if width == 1:
                self.op(f"ld.{space}.b32 {regs[0]}, {where}")
            else:
                self.op(f"ld.{space}.v{width}.b32 {{{', '.join(regs)}}}, {where}")
            out += regs
            i += width
        t = ref.t[1] if isinstance(ref.t, tuple) and ref.t[0] == "atomic" else ref.t
        return Val(t, out)

    def store(self, ref, v):
        v = self.as_type(v, ref.t) if not (isinstance(ref.t, tuple) and ref.t[0] == "atomic") else self.cast(v, ref.t[1])
        flat = self.m.flat(ref.t)
        if isinstance(ref, RegRef):
            # Copy first: the source may name the registers being written.
            for d, x, (t, _) in zip(ref.regs, v.c, flat):
                self.move(d, x, t)
            return
        if isinstance(ref, DynRef):
            for k, option in enumerate(ref.options):
                p = self.compare(U32, "==", ref.index, k)
                for d, x, (t, _) in zip(option, v.c, flat):
                    self.move(d, self.pick(t, p, x, d), t)
            return
        i = 0
        while i < len(flat):
            width = 1
            for w in (4, 2):
                if i + w <= len(flat) and all(
                    flat[i + k][1] == flat[i][1] + 4 * k for k in range(w)
                ) and (ref.off + flat[i][1]) % (4 * w) == 0 and self.m.align(ref.t) >= 4 * w:
                    width = w
                    break
            regs = [self.as_reg(v.c[i + k], flat[i + k][0]) for k in range(width)]
            where = self.address(ref, flat[i][1])
            if width == 1:
                self.op(f"st.{ref.space}.b32 {where}, {regs[0]}")
            else:
                self.op(f"st.{ref.space}.v{width}.b32 {where}, {{{', '.join(regs)}}}")
            i += width

    def element(self, ref, idx):
        """ref[idx] for memory, register arrays, vectors and matrices."""
        t = ref.t
        if t[0] == "array":
            el, n = t[1], t[2]
        elif t[0] == "vec":
            el, n = t[2], t[1]
        elif t[0] == "mat":
            el, n = ("vec", t[2], F32), t[1]
        else:
            raise TypeError(t)
        it = self.elem(idx.t)
        i = idx.c[0]
        if isinstance(ref, MemRef):
            step = self.m.stride(el) if t[0] == "array" else 4 if t[0] == "vec" else (8 if t[2] == 2 else 16)
            if not is_reg(i):
                return MemRef(el, ref.space, ref.base, ref.off + int(i) * step, ref.ro)
            base = ref.base
            if not base.startswith("%"):
                d = self.reg("rd")
                self.op(f"mov.b64 {d}, {base}")
                base = d
            d = self.reg("rd")
            self.op(f"mad.wide.{'s' if it == I32 else 'u'}32 {d}, {i}, {step}, {base}")
            return MemRef(el, ref.space, d, ref.off, ref.ro)
        size = self.m.ncomp(el)
        parts = ref.regs if isinstance(ref, RegRef) else ref.c
        options = [parts[k * size:(k + 1) * size] for k in range(n)]
        if not is_reg(i):
            return RegRef(el, options[int(i)]) if isinstance(ref, RegRef) else Val(el, options[int(i)])
        if isinstance(ref, Val) and all(not is_reg(c) for c in ref.c):
            # Constant table: put it in the constant bank.
            key = (el, tuple(ref.c))
            name = self.tables.setdefault(key, f"table_{self.name}_{len(self.tables)}")
            d, a = self.reg("rd"), self.reg("rd")
            self.op(f"mov.b64 {d}, {name}")
            self.op(f"mad.wide.{'s' if it == I32 else 'u'}32 {a}, {i}, {4 * size}, {d}")
            flat = self.m.flat(el)
            regs = [self.reg(ft) for ft, _ in flat]
            for k, r in enumerate(regs):
                self.op(f"ld.const.b32 {r}, [{a}+{4 * k}]")
            return Val(el, regs)
        return DynRef(el, options, i)

    SWIZZLE = {c: i for s in ("xyzw", "rgba") for i, c in enumerate(s)}

    def member(self, ref, name):
        t = ref.t
        if isinstance(t, tuple) and t[0] == "struct":
            if isinstance(ref, MemRef):
                off, ft = self.m.field_offset(t, name)
                return MemRef(ft, ref.space, ref.base, ref.off + off, ref.ro)
            if isinstance(ref, DynRef):
                ref = self.load(ref)
            parts = ref.regs if isinstance(ref, RegRef) else ref.c
            at = 0
            for n, ft in self.m.fields(t):
                k = self.m.ncomp(ft)
                if n == name:
                    return RegRef(ft, parts[at:at + k]) if isinstance(ref, RegRef) else Val(ft, parts[at:at + k])
                at += k
            raise KeyError(name)
        idx = [self.SWIZZLE[c] for c in name]
        if isinstance(ref, DynRef):
            options = [[o[i] for i in idx] for o in ref.options]
            return DynRef(t[2] if len(idx) == 1 else ("vec", len(idx), t[2]), options, ref.index)
        if isinstance(ref, MemRef):
            if len(idx) == 1:
                return MemRef(t[2], ref.space, ref.base, ref.off + 4 * idx[0], ref.ro)
            if idx == list(range(idx[0], idx[0] + len(idx))) and idx[0] == 0:
                return MemRef(("vec", len(idx), t[2]), ref.space, ref.base, ref.off, ref.ro)
            ref = self.load(ref)
        parts = ref.regs if isinstance(ref, RegRef) else ref.c
        el = t[2]
        out = [parts[i] for i in idx]
        rt = el if len(idx) == 1 else ("vec", len(idx), el)
        return RegRef(rt, out) if isinstance(ref, RegRef) else Val(rt, out)

    # -- names -----------------------------------------------------------
    def lookup(self, name):
        for s in reversed(self.scopes):
            if name in s:
                return s[name]
        if name in self.m.consts:
            _, _, t, init = self.m.consts[name]
            if name in self.opt.overrides:
                v = Val(self.m.resolve(t) or AF, [self.opt.overrides[name]])
            else:
                keep, self.scopes = self.scopes, [{}]
                v = self.rv(init)
                self.scopes = keep
                if t:
                    v = self.as_type(v, self.m.resolve(t))
            self.scopes[0][name] = v
            return v
        if name in self.m.globals:
            return self.global_ref(name)
        raise NameError(name)

    def declare(self, name, v):
        self.scopes[-1][name] = v

    def new_var(self, t):
        return RegRef(t, [self.reg(ft) for ft, _ in self.m.flat(t)])

    def zero(self, t):
        return Val(t, [False if ft == BOOL else 0.0 if ft == F32 else 0 for ft, _ in self.m.flat(t)])

    # -- expressions -----------------------------------------------------
    def rv(self, e):
        return self.load(self.ev(e))

    def ev(self, e):
        k = e[0]
        if k == "num":
            s = e[1]
            if s[-1] == "u":
                return Val(U32, [int(s[:-1], 0)])
            if s[-1] == "i" and not s.startswith("0x"):
                return Val(I32, [int(s[:-1])])
            if s.startswith(("0x", "0X")):
                return Val(AI, [int(s, 0)])
            if s[-1] in "fh":
                return Val(F32, [f32(float(s[:-1]))])
            if any(c in s for c in ".eE"):
                return Val(AF, [float(s)])
            return Val(AI, [int(s)])
        if k == "bool":
            return Val(BOOL, [e[1]])
        if k == "id":
            return self.lookup(e[1])
        if k == "field":
            return self.member(self.ev(e[1]), e[2])
        if k == "index":
            base = self.ev(e[1])
            return self.element(base, self.rv(e[2]))
        if k == "un":
            return self.ev_unary(e)
        if k == "bin":
            return self.ev_binary(e)
        if k == "bitcast":
            v = self.concrete(self.rv(e[2]))
            to = self.m.resolve(e[1])
            et, ft = self.elem(to), self.elem(v.t)
            out = []
            for x in v.c:
                if (et == F32) == (ft == F32):
                    out.append(x)
                elif not is_reg(x):
                    out.append(struct.unpack("<f", struct.pack("<I", x))[0] if et == F32 else bits(x))
                else:
                    d = self.reg(et)
                    self.op(f"mov.b32 {d}, {x}")
                    out.append(d)
            return Val(to, out)
        if k == "make":
            return self.construct(self.m.resolve(e[1]), [self.rv(a) for a in e[2]])
        if k == "call":
            return self.call(e[1], e[2])
        raise NotImplementedError(k)

    def ev_unary(self, e):
        op = e[1]
        if op == "&":
            return self.ev(e[2])
        if op == "*":
            return self.ev(e[2])
        v = self.rv(e[2])
        t = self.elem(v.t)
        if op == "-":
            return Val(v.t, [self.neg(t, x) if t not in (AI, AF) else -x for x in v.c])
        if op == "!":
            return Val(v.t, [self.lnot(x) for x in v.c])
        return Val(v.t, [self.emit("not.b32", t, x) if is_reg(x) else self.fold(t, ~x) for x in v.c])

    def pure(self, e):
        """Cheap to evaluate speculatively and free of memory access."""
        k = e[0]
        if k in ("num", "bool"):
            return True
        if k == "id":
            return e[1] not in self.m.globals or self.m.globals[e[1]][3] == "uniform"
        if k == "field":
            return self.pure(e[1])
        if k == "index":
            return False
        if k == "un":
            return self.pure(e[2])
        if k == "bin":
            return self.pure(e[2]) and self.pure(e[3])
        if k == "bitcast":
            return self.pure(e[2])
        if k == "make":
            return all(self.pure(a) for a in e[2])
        if k == "call":
            return e[1] not in self.m.fns and not e[1].startswith("texture") and all(self.pure(a) for a in e[2])
        return False

    def ev_binary(self, e):
        op = e[1]
        if op in ("&&", "||"):
            a = self.rv(e[2]).c[0]
            if not is_reg(a):
                if op == "&&":
                    return self.rv(e[3]) if a else Val(BOOL, [False])
                return Val(BOOL, [True]) if a else self.rv(e[3])
            if self.pure(e[3]):
                return Val(BOOL, [self.bitop(BOOL, "&" if op == "&&" else "|", a, self.rv(e[3]).c[0])])
            d = self.reg(BOOL)
            self.move(d, a, BOOL)
            end = self.label("sc")
            self.op(f"@{'!' if op == '&&' else ''}{d} bra {end}")
            self.move(d, self.rv(e[3]).c[0], BOOL)
            self.place(end)
            return Val(BOOL, [d])
        a, b = self.rv(e[2]), self.rv(e[3])
        ma = isinstance(a.t, tuple) and a.t[0] == "mat"
        mb = isinstance(b.t, tuple) and b.t[0] == "mat"
        if op == "*" and (ma or mb):
            return self.mat_mul(self.concrete(a), self.concrete(b))
        if op in ("<<", ">>"):
            a, b = self.concrete(a) if not (self.elem(a.t) == AI and not is_reg(b.c[0])) else a, self.cast(b, U32)
            t = self.elem(a.t)
            n = max(len(a.c), len(b.c))
            ca, cb = (a.c * n if len(a.c) == 1 else a.c), (b.c * n if len(b.c) == 1 else b.c)
            if t == AI:
                return Val(a.t, [x << y if op == "<<" else x >> y for x, y in zip(ca, cb)])
            return Val(a.t if len(a.c) >= len(b.c) else self.with_elem(b.t, t), [self.shift(t, op, x, y) for x, y in zip(ca, cb)])
        t, rt, ca, cb = self.unify(a, b)
        if op in ("==", "!=", "<", ">", "<=", ">="):
            return Val(self.with_elem(rt, BOOL), [self.compare(t, op, x, y) for x, y in zip(ca, cb)])
        if op in ("&", "|", "^"):
            return Val(rt, [self.bitop(t, op, x, y) for x, y in zip(ca, cb)])
        f = {"+": self.add, "-": self.sub, "*": self.mul, "/": self.div, "%": self.rem}[op]
        return Val(rt, [f(t, x, y) for x, y in zip(ca, cb)])

    def dot_ops(self, a, b, t=F32):
        s = self.mul(t, a[0], b[0])
        for x, y in zip(a[1:], b[1:]):
            s = self.add(t, s, self.mul(t, x, y))
        return s

    def mat_mul(self, a, b):
        ma, mb = a.t[0] == "mat" if isinstance(a.t, tuple) else False, b.t[0] == "mat" if isinstance(b.t, tuple) else False
        if ma and mb:
            rows, inner, cols = a.t[2], a.t[1], b.t[1]
            out = []
            for c in range(cols):
                for r in range(rows):
                    out.append(self.dot_ops([a.c[k * rows + r] for k in range(inner)], b.c[c * inner:(c + 1) * inner]))
            return Val(("mat", cols, rows), out)
        if ma and isinstance(b.t, tuple) and b.t[0] == "vec":
            rows, cols = a.t[2], a.t[1]
            return Val(("vec", rows, F32), [self.dot_ops([a.c[k * rows + r] for k in range(cols)], b.c) for r in range(rows)])
        if mb and isinstance(a.t, tuple) and a.t[0] == "vec":
            rows, cols = b.t[2], b.t[1]
            return Val(("vec", cols, F32), [self.dot_ops(a.c, b.c[k * rows:(k + 1) * rows]) for k in range(cols)])
        m, s = (a, b) if ma else (b, a)
        return Val(m.t, [self.mul(F32, x, self.cast(s, F32).c[0]) for x in m.c])

    def construct(self, t, args):
        if isinstance(t, str):
            if not args:
                return self.zero(t)
            v = args[0]
            return Val(t, [self.convert(v.c[0], self.elem(v.t), t)])
        if t[0] == "vec":
            if not args:
                return self.zero(t)
            out = []
            for v in args:
                e = self.elem(v.t)
                out += [self.convert(x, e, t[2]) for x in v.c]
            if len(out) == 1:
                out *= t[1]
            if len(out) != t[1]:
                raise TypeError("vector size")
            return Val(t, out)
        if t[0] == "mat":
            return Val(t, [self.convert(x, self.elem(v.t), F32) for v in args for x in v.c])
        if t[0] == "array":
            if t[1] is None:
                el = self.concrete(args[0]).t
                t = ("array", el, len(args))
            return Val(t, [x for v in args for x in self.as_type(v, t[1]).c])
        raise NotImplementedError(t)

    # -- calls -----------------------------------------------------------
    def call(self, name, args):
        if name in self.opt.hooks:
            return self.opt.hooks[name](self, args)
        if name in self.m.structs:
            t = ("struct", name)
            if not args:
                return self.zero(t)
            out = []
            for (n, ft), a in zip(self.m.fields(t), args):
                v = self.as_type(self.rv(a), ft)
                if len(v.c) != self.m.ncomp(ft):
                    raise TypeError(f"{name}.{n}")
                out += v.c
            return Val(t, out)
        if name in self.m.fns:
            if name in self.opt.outline and not (self.outlined and self.name == name):
                return self.call_outlined(name, args)
            return self.call_inline(name, args)
        f = getattr(self, "b_" + name, None)
        if not f:
            raise NotImplementedError("builtin " + name)
        return f(args)

    def bind(self, fn, args):
        scope = {}
        for (pname, pt, _), a in zip(fn[2], args):
            pt = self.m.resolve(pt)
            if isinstance(pt, tuple) and pt[0] == "ptr":
                scope[pname] = self.ev(a)
            else:
                scope[pname] = self.as_type(self.rv(a), pt)
        return scope

    def returns(self, body):
        n = 0
        for s in body:
            if s[0] == "return":
                n += 1
            elif s[0] == "if":
                n += self.returns(s[2]) + self.returns(s[3] or [])
            elif s[0] == "block":
                n += self.returns(s[1])
            elif s[0] == "for":
                n += self.returns(s[4])
        return n

    def call_inline(self, name, args):
        fn = self.m.fns[name]
        scope = self.bind(fn, args)
        ret = self.m.resolve(fn[3])
        body = fn[4]
        self.depth += 1
        if self.depth > 24:
            raise RecursionError(name)
        saved = (self.scopes, self.ret, self.loops, self.fn_exit)
        self.scopes = [self.scopes[0], scope]
        self.loops = []
        single = self.returns(body) == 1 and body and body[-1][0] == "return"
        result = None
        if ret is None or single:
            self.ret = None
            self.fn_exit = self.label("ret") if ret is None and self.returns(body) else None
            self.scopes.append({})
            for st in body[:-1] if single else body:
                self.stmt(st)
            if single and body[-1][1] is not None:
                result = self.as_type(self.rv(body[-1][1]), ret)
            self.scopes.pop()
            if self.fn_exit:
                self.place(self.fn_exit)
        else:
            slot = self.new_var(ret)
            self.ret = slot
            self.fn_exit = self.label("ret")
            self.run(body)
            self.place(self.fn_exit)
            result = Val(ret, [self.copy(r, t) for r, (t, _) in zip(slot.regs, self.m.flat(ret))])
        self.scopes, self.ret, self.loops, self.fn_exit = saved
        self.depth -= 1
        return result

    def call_outlined(self, name, args):
        fn = self.m.fns[name]
        vals = [self.as_type(self.rv(a), self.m.resolve(pt)) for a, (_, pt, _) in zip(args, fn[2])]
        fixed = tuple(v.c[0] if v.t == BOOL and not is_reg(v.c[0]) else None for v in vals)
        key = name + "".join("_any" if x is True else "_near" if x is False else "" for x in fixed)
        if key not in self.funcs:
            self.funcs[key] = self.compile_outlined(key, fn, fixed)
        text, resources, inner = self.funcs[key]
        ret = self.m.resolve(fn[3])
        flat_ret = self.m.flat(ret)
        operands = []
        for v, x in zip(vals, fixed):
            if x is None:
                for c, (t, _) in zip(v.c, self.m.flat(v.t)):
                    operands.append((self.as_reg(c, t), "b32"))
        for r, size, kind in resources:
            operands.append((self.param(r, size, kind), "b64" if size == 8 else "b32"))
        out = [self.reg(t if t != BOOL else U32) for t, _ in flat_ret]
        self.op("{")
        self.lines[-1] = self.lines[-1][:-1]
        for i, (r, w) in enumerate(operands):
            self.op(f".param .{w} a{i}")
            self.op(f"st.param.{w} [a{i}+0], {r}")
        self.op(f".param .align 16 .b8 rv[{4 * len(flat_ret)}]")
        self.op(f"call.uni (rv), {key}, ({', '.join('a%d' % i for i in range(len(operands)))})")
        for i, r in enumerate(out):
            self.op(f"ld.param.b32 {r}, [rv+{4 * i}]")
        self.lines.append("\t}")
        return Val(ret, [self.compare(U32, "!=", r, 0) if t == BOOL else r for r, (t, _) in zip(out, flat_ret)])

    def compile_outlined(self, key, fn, fixed):
        g = Gen(self.m, key)
        g.outlined = True
        scope, heads, body = {}, [], []
        n = 0
        for (pname, pt, _), x in zip(fn[2], fixed):
            pt = self.m.resolve(pt)
            if x is not None:
                scope[pname] = Val(BOOL, [x])
                continue
            regs = []
            for t, _ in self.m.flat(pt):
                r = g.reg(t)
                heads.append(f".param .b32 p{n}")
                body.append(f"\tld.param.b32 {r}, [p{n}];")
                regs.append(r)
                n += 1
            scope[pname] = Val(pt, regs)
        ret = self.m.resolve(fn[3])
        slot = g.new_var(ret)
        g.scopes.append(scope)
        g.ret = slot
        g.fn_exit = g.label("exit")
        g.run(fn[4])
        g.place(g.fn_exit)
        for i, (r, (t, _)) in enumerate(zip(slot.regs, self.m.flat(ret))):
            x = g.pick(U32, r, 1, 0) if t == BOOL else r
            g.op(f"st.param.b32 [rv+{4 * i}], {x}")
        g.op("ret")
        resources = []
        for name, (size, kind) in g.params.items():
            heads.append(f".param .{'b64' if size == 8 else 'b32'} p{n}")
            body.append(f"\tld.param.{'b64' if size == 8 else 'b32'} {g.resources[name]}, [p{n}];")
            resources.append((name, size, kind))
            n += 1
        text = g.table_text() + (
            f".func (.param .align 16 .b8 rv[{4 * self.m.ncomp(ret)}]) {key} ({', '.join(heads)})\n{{\n"
            + g.registers() + "\n".join(body + g.finished()) + "\n}\n"
        )
        return text, resources, g.funcs

    def registers(self):
        types = dict(f=".f32", r=".b32", rd=".b64", p=".pred", h=".b16")
        return "".join(f"\t.reg {types[k]} %{k}<{n + 1}>;\n" for k, n in self.count.items() if n)

    def table_text(self):
        out = ""
        for (el, data), name in self.tables.items():
            t = self.m.flat(el)[0][0]
            kind = "f32" if t == F32 else "b32"
            out += f".const .align 4 .{kind} {name}[{len(data)}] = {{{', '.join(self.imm(x, t) for x in data)}}};\n"
        return out

    # -- statements ------------------------------------------------------
    def run(self, body):
        self.scopes.append({})
        for s in body:
            self.stmt(s)
            if s[0] in ("return", "break", "continue", "discard"):
                break
        self.scopes.pop()

    def stmt(self, s):
        k = s[0]
        if k in ("let", "const"):
            v = self.rv(s[3])
            v = self.as_type(v, self.m.resolve(s[2])) if s[2] else (v if k == "const" else self.concrete(v))
            self.declare(s[1], v)
        elif k == "var":
            t = self.m.resolve(s[2]) if s[2] else None
            v = self.concrete(self.rv(s[3])) if s[3] and not t else self.as_type(self.rv(s[3]), t) if s[3] else self.zero(t)
            ref = self.new_var(t or v.t)
            self.store(ref, v)
            self.declare(s[1], ref)
        elif k == "assign":
            if s[2] == ("id", "_"):
                self.rv(s[3])
                return
            ref = self.ev(s[2])
            if s[1]:
                v = self.combine(s[1], self.load(ref), self.rv(s[3]))
            else:
                v = self.rv(s[3])
            self.store(ref, v)
        elif k == "expr":
            self.ev(s[1])
        elif k == "block":
            self.run(s[1])
        elif k == "if":
            self.branch(s)
        elif k == "for":
            self.loop(s)
        elif k == "return":
            if s[1] is not None and self.ret is not None:
                self.store(self.ret, self.rv(s[1]))
            self.op("bra " + self.fn_exit)
        elif k == "break":
            self.op("bra " + self.loops[-1][0])
            self.loops[-1][2].add("break")
        elif k == "continue":
            self.op("bra " + self.loops[-1][1])
            self.loops[-1][2].add("continue")
        elif k == "discard":
            self.op("bra " + self.discard_label)
        else:
            raise NotImplementedError(k)

    def combine(self, op, a, b):
        self.scopes.append({"$a": a, "$b": b})
        v = self.ev_binary(("bin", op, ("id", "$a"), ("id", "$b")))
        self.scopes.pop()
        return v

    def branch(self, s):
        p = self.rv(s[1]).c[0]
        if not is_reg(p):
            self.run(s[2] if p else s[3] or [])
            return
        end = self.label("fi")
        if s[3]:
            other = self.label("else")
            self.op(f"@!{p} bra {other}")
            self.run(s[2])
            self.op("bra " + end)
            self.place(other)
            self.run(s[3])
        else:
            self.op(f"@!{p} bra {end}")
            self.run(s[2])
        self.place(end)

    def cost(self, node, seen=()):
        """Syntax nodes after inlining, to bound unrolling."""
        if not isinstance(node, (tuple, list)):
            return 0
        n = 1
        if isinstance(node, tuple) and node and node[0] == "call" and node[1] in self.m.fns:
            if node[1] not in self.opt.outline and node[1] not in seen:
                n += self.cost(self.m.fns[node[1]][4], seen + (node[1],))
        for x in node:
            n += self.cost(x, seen)
        return n

    def assigns(self, body, name):
        if not isinstance(body, (tuple, list)):
            return False
        if isinstance(body, tuple) and body and body[0] == "assign":
            t = body[2]
            while t[0] in ("field", "index"):
                t = t[1]
            if t == ("id", name):
                return True
        if isinstance(body, tuple) and len(body) == 3 and body[0] == "un" and body[1] == "&" and body[2] == ("id", name):
            return True
        return any(self.assigns(x, name) for x in body)

    def loop(self, s):
        _, init, cond, step, body = s
        self.scopes.append({})
        values = self.trip(init, cond, step, body)
        end, cont = self.label("end"), self.label("next")
        if values is not None:
            for v in values:
                cont = self.label("next")
                used = set()
                self.loops.append((end, cont, used))
                self.scopes.append({init[1]: v})
                self.run(body)
                self.scopes.pop()
                self.loops.pop()
                if "continue" in used:
                    self.place(cont)
            self.place(end)
            self.scopes.pop()
            return
        if init:
            self.stmt(init)
        top = self.label("loop")
        if not step:
            cont = top
        self.place(top)
        if cond:
            p = self.rv(cond).c[0]
            if is_reg(p):
                self.op(f"@!{p} bra {end}")
            elif not p:
                self.op("bra " + end)
        self.loops.append((end, cont, set()))
        self.run(body)
        self.loops.pop()
        if step:
            self.place(cont)
            self.stmt(step)
        self.op("bra " + top)
        self.place(end)
        self.scopes.pop()

    def trip(self, init, cond, step, body):
        """Constant loop values, or None if the loop must stay a loop."""
        if not init or init[0] != "var" or not init[3] or not cond or not step or step[0] != "assign":
            return None
        name = init[1]
        if step[2] != ("id", name) or self.assigns(body, name):
            return None
        g = Gen(self.m, "trip")
        g.scopes = self.scopes + [{}]
        g.count = dict(self.count)
        try:
            v = g.concrete(g.rv(init[3]))
            if init[2]:
                v = g.as_type(v, self.m.resolve(init[2]))
            out = []
            while True:
                g.scopes[-1] = {name: v}
                c = g.rv(cond).c[0]
                if is_reg(c) or any(is_reg(x) for x in v.c):
                    return None
                if not c:
                    break
                out.append(v)
                if len(out) > self.opt.max_trip:
                    return None
                nxt = g.rv(step[3])
                if step[1]:
                    nxt = g.combine(step[1], v, nxt)
                v = g.as_type(nxt, v.t)
        except (NotImplementedError, TypeError):
            return None
        if g.lines:
            return None
        if len(out) * self.cost(body) > self.opt.budget and not self.needs_unroll(body, name):
            return None
        return out

    def needs_unroll(self, body, name):
        """The loop variable selects from registers."""
        if not isinstance(body, (tuple, list)):
            return False
        if isinstance(body, tuple) and body and body[0] == "index" and body[1][0] == "id":
            for sc in reversed(self.scopes):
                if body[1][1] in sc:
                    v = sc[body[1][1]]
                    parts = v.regs if isinstance(v, RegRef) else v.c if isinstance(v, Val) else []
                    if any(is_reg(x) for x in parts):
                        return True
                    break
        return any(self.needs_unroll(x, name) for x in body)

    # -- builtins --------------------------------------------------------
    def vals(self, args):
        return [self.rv(a) for a in args]

    def fargs(self, args):
        return [self.cast(self.rv(a), F32) for a in args]

    def zip2(self, a, b, f):
        t, rt, ca, cb = self.unify(a, b)
        if t in (AI, AF):
            t, ca, cb = F32, [float(x) for x in ca], [float(x) for x in cb]
            rt = self.with_elem(rt, F32)
        return Val(rt, [f(t, x, y) for x, y in zip(ca, cb)])

    def b_min(self, a):
        return self.zip2(*self.vals(a), lambda t, x, y: self.minmax(t, x, y, "min"))

    def b_max(self, a):
        return self.zip2(*self.vals(a), lambda t, x, y: self.minmax(t, x, y, "max"))

    def b_clamp(self, a):
        x, lo, hi = self.vals(a)
        v = self.zip2(x, lo, lambda t, p, q: self.minmax(t, p, q, "max"))
        return self.zip2(v, hi, lambda t, p, q: self.minmax(t, p, q, "min"))

    def map1(self, a, name):
        v = self.concrete(self.rv(a[0]))
        t = self.elem(v.t)
        return Val(v.t, [self.unary_op(name, x, t) for x in v.c])

    def fmap(self, a, f):
        v = self.cast(self.concrete(self.rv(a[0])), F32)
        return Val(v.t, [f(x) for x in v.c])

    def b_abs(self, a):
        return self.map1(a, "abs")

    def b_sqrt(self, a):
        return self.fmap(a, lambda x: self.unary_op("sqrt", x))

    def b_inverseSqrt(self, a):
        return self.fmap(a, lambda x: self.unary_op("rsqrt", x))

    def b_sin(self, a):
        return self.fmap(a, lambda x: self.unary_op("sin", x))

    def b_cos(self, a):
        return self.fmap(a, lambda x: self.unary_op("cos", x))

    def b_floor(self, a):
        return self.fmap(a, lambda x: self.unary_op("floor", x))

    def b_ceil(self, a):
        return self.fmap(a, lambda x: self.unary_op("ceil", x))

    def b_round(self, a):
        return self.fmap(a, lambda x: self.unary_op("round", x))

    def b_tanh(self, a):
        return self.fmap(a, lambda x: self.unary_op("tanh", x))

    def b_log2(self, a):
        return self.fmap(a, lambda x: self.unary_op("log2", x))

    def b_exp(self, a):
        return self.fmap(a, lambda x: self.unary_op("exp2", self.mul(F32, x, f32(1.4426950408889634))))

    def b_fract(self, a):
        return self.fmap(a, lambda x: self.sub(F32, x, self.unary_op("floor", x)))

    def b_sign(self, a):
        def f(x):
            if not is_reg(x):
                return float((x > 0) - (x < 0))
            neg = self.pick(F32, self.compare(F32, "<", x, 0.0), -1.0, 0.0)
            return self.pick(F32, self.compare(F32, ">", x, 0.0), 1.0, neg)
        return self.fmap(a, f)

    def power(self, x, y):
        if not is_reg(y) and y in (2.0, 3.0, 4.0, 5.0):
            s = self.mul(F32, x, x)
            if y == 2:
                return s
            if y == 3:
                return self.mul(F32, s, x)
            q = self.mul(F32, s, s)
            return q if y == 4 else self.mul(F32, q, x)
        return self.unary_op("exp2", self.mul(F32, y, self.unary_op("log2", x)))

    def b_pow(self, a):
        return self.zip2(*self.fargs(a), lambda t, x, y: self.power(x, y))

    def b_fma(self, a):
        x, y, z = self.fargs(a)
        return Val(x.t, [self.fma(p, q, r) for p, q, r in zip(x.c, y.c, z.c)])

    def b_atan2(self, a):
        y, x = self.fargs(a)

        def f(p, q):
            # Minimax odd polynomial on [0, 1], then octant fixes.
            ay, ax = self.unary_op("abs", p), self.unary_op("abs", q)
            hi, lo = self.minmax(F32, ax, ay, "max"), self.minmax(F32, ax, ay, "min")
            r = self.div(F32, lo, self.minmax(F32, hi, 1e-30, "max"))
            s = self.mul(F32, r, r)
            poly = 0.0028662257
            for c in (-0.0161657367, 0.0429096138, -0.0752896400, 0.1065626393, -0.1420889944, 0.1999355085, -0.3333314528):
                poly = self.add(F32, self.mul(F32, poly, s), f32(c)) if is_reg(poly) else self.emit(
                    f"fma.rn{self.opt.ftz}.f32", F32, s, f32(poly), f32(c))
            t = self.add(F32, self.mul(F32, self.mul(F32, poly, s), r), r)
            t = self.pick(F32, self.compare(F32, ">", ay, ax), self.sub(F32, f32(math.pi / 2), t), t)
            t = self.pick(F32, self.compare(F32, "<", q, 0.0), self.sub(F32, f32(math.pi), t), t)
            return self.pick(F32, self.compare(F32, "<", p, 0.0), self.neg(F32, t), t)

        return Val(y.t, [f(p, q) for p, q in zip(y.c, x.c)])

    def b_dot(self, a):
        x, y = self.vals(a)
        t, _, ca, cb = self.unify(x, y)
        return Val(t, [self.dot_ops(ca, cb, t)])

    def b_cross(self, a):
        x, y = self.fargs(a)
        a, b = x.c, y.c
        out = []
        for i, j in ((1, 2), (2, 0), (0, 1)):
            out.append(self.sub(F32, self.mul(F32, a[i], b[j]), self.mul(F32, a[j], b[i])))
        return Val(x.t, out)

    def b_length(self, a):
        v = self.fargs(a)[0]
        if len(v.c) == 1:
            return Val(F32, [self.unary_op("abs", v.c[0])])
        return Val(F32, [self.unary_op("sqrt", self.dot_ops(v.c, v.c))])

    def b_distance(self, a):
        x, y = self.fargs(a)
        d = [self.sub(F32, p, q) for p, q in zip(x.c, y.c)]
        return Val(F32, [self.unary_op("sqrt", self.dot_ops(d, d))])

    def b_normalize(self, a):
        v = self.fargs(a)[0]
        s = self.unary_op("rsqrt", self.dot_ops(v.c, v.c))
        return Val(v.t, [self.mul(F32, x, s) for x in v.c])

    def b_reflect(self, a):
        i, n = self.fargs(a)
        d = self.mul(F32, self.dot_ops(n.c, i.c), 2.0)
        return Val(i.t, [self.sub(F32, x, self.mul(F32, d, y)) for x, y in zip(i.c, n.c)])

    def b_mix(self, a):
        x, y, t = self.fargs(a)
        w = t.c * len(x.c) if len(t.c) == 1 else t.c
        return Val(x.t, [self.add(F32, p, self.mul(F32, r, self.sub(F32, q, p))) for p, q, r in zip(x.c, y.c, w)])

    def b_smoothstep(self, a):
        lo, hi, x = self.fargs(a)
        n = len(x.c)
        out = []
        for p, q, r in zip(lo.c * n if len(lo.c) < n else lo.c, hi.c * n if len(hi.c) < n else hi.c, x.c):
            if self.opt.saturate and is_reg(r) and not is_reg(p) and not is_reg(q):
                k = 1.0 / (f32(q) - f32(p))
                t = self.emit(f"fma.rn{self.opt.ftz}.f32", F32, r, f32(k), f32(-f32(p) * k))
            else:
                t = self.div(F32, self.sub(F32, r, p), self.sub(F32, q, p))
            t = self.minmax(F32, self.minmax(F32, t, 0.0, "max"), 1.0, "min")
            out.append(self.mul(F32, self.mul(F32, t, t), self.sub(F32, 3.0, self.mul(F32, 2.0, t))))
        return Val(x.t, out)

    def b_select(self, a):
        f, t, p = self.vals(a)
        et, rt, cf, ct = self.unify(f, t)
        if et in (AI, AF):
            f, t = self.concrete(f), self.concrete(t)
            et, rt, cf, ct = self.unify(f, t)
        cp = p.c * len(cf) if len(p.c) == 1 else p.c
        return Val(rt, [self.pick(et, q, y, x) for x, y, q in zip(cf, ct, cp)])

    def b_any(self, a):
        v = self.rv(a[0])
        out = v.c[0]
        for x in v.c[1:]:
            out = self.bitop(BOOL, "|", out, x)
        return Val(BOOL, [out])

    def b_all(self, a):
        v = self.rv(a[0])
        out = v.c[0]
        for x in v.c[1:]:
            out = self.bitop(BOOL, "&", out, x)
        return Val(BOOL, [out])

    def b_transpose(self, a):
        m = self.rv(a[0])
        c, r = m.t[1], m.t[2]
        return Val(("mat", r, c), [m.c[k * r + j] for j in range(r) for k in range(c)])

    def b_firstTrailingBit(self, a):
        x = self.concrete(self.rv(a[0])).c[0]
        if not is_reg(x):
            return Val(U32, [(x & -x).bit_length() - 1 if x else 0xFFFFFFFF])
        return Val(U32, [self.emit("bfind.shiftamt.u32", U32, self.emit("brev.b32", U32, x))])

    def b_firstLeadingBit(self, a):
        x = self.concrete(self.rv(a[0])).c[0]
        if not is_reg(x):
            return Val(U32, [x.bit_length() - 1 if x else 0xFFFFFFFF])
        return Val(U32, [self.emit("bfind.u32", U32, x)])

    def b_reverseBits(self, a):
        return Val(U32, [self.emit("brev.b32", U32, self.as_reg(self.rv(a[0]).c[0], U32))])

    def pixel_half(self, x):
        """Render targets truncate toward zero when they store a half."""
        if not is_reg(x):
            return self.half(x)
        h = self.reg("h")
        self.op(f"cvt.rz.f16.f32 {h}, {x}")
        return h

    def half(self, x):
        h = self.reg("h")
        self.op(f"cvt.rn.f16.f32 {h}, {self.as_reg(x, F32)}")
        return h

    def b_pack2x16float(self, a):
        v = self.fargs(a)[0]
        lo, hi = self.half(v.c[0]), self.half(v.c[1])
        d = self.reg(U32)
        self.op(f"mov.b32 {d}, {{{lo}, {hi}}}")
        return Val(U32, [d])

    def b_unpack2x16float(self, a):
        x = self.as_reg(self.rv(a[0]).c[0], U32)
        lo, hi = self.reg("h"), self.reg("h")
        self.op(f"mov.b32 {{{lo}, {hi}}}, {x}")
        return Val(("vec", 2, F32), [self.from_half(lo), self.from_half(hi)])

    def from_half(self, h):
        d = self.reg(F32)
        self.op(f"cvt.f32.f16 {d}, {h}")
        return d

    def b_pack4x8unorm(self, a):
        v = self.fargs(a)[0]
        word = 0
        for i, x in enumerate(v.c):
            y = self.minmax(F32, self.minmax(F32, x, 0.0, "max"), 1.0, "min")
            y = self.mul(F32, y, 255.0)
            if is_reg(y):
                d = self.reg(U32)
                self.op(f"cvt.rni.u32.f32 {d}, {y}")
                y = d
            else:
                y = int(round(y))
            word = self.bitop(U32, "|", word, self.shift(U32, "<<", y, 8 * i))
        return Val(U32, [word])

    def b_unpack4x8unorm(self, a):
        x = self.as_reg(self.rv(a[0]).c[0], U32)
        out = []
        for i in range(4):
            d = self.reg(U32)
            self.op(f"bfe.u32 {d}, {x}, {8 * i}, 8")
            out.append(self.mul(F32, self.convert(d, U32, F32), f32(1 / 255)))
        return Val(("vec", 4, F32), out)

    def b_arrayLength(self, a):
        e = a[0][2] if a[0][0] == "un" else a[0]
        return Val(U32, [self.param(e[1] + "_n", 4, "length")])

    def b_workgroupBarrier(self, a):
        self.op("bar.sync 0")

    def b_atomicLoad(self, a):
        return self.load(self.ev(a[0]))

    def b_atomicStore(self, a):
        self.store(self.ev(a[0]), self.rv(a[1]))

    def atomic(self, a, op):
        ref = self.ev(a[0])
        v = self.cast(self.rv(a[1]), ref.t[1])
        d = self.reg(ref.t[1])
        self.op(f"atom.{ref.space}.{op}.{'s' if ref.t[1] == I32 else 'u'}32 {d}, {self.address(ref, 0)}, {self.imm(v.c[0], ref.t[1])}")
        return Val(ref.t[1], [d])

    def b_atomicAdd(self, a):
        return self.atomic(a, "add")

    def b_atomicMin(self, a):
        return self.atomic(a, "min")

    def b_atomicMax(self, a):
        return self.atomic(a, "max")

    def reduce(self, a, op):
        """Across the 32 lanes of a warp, all of which must be running."""
        v = self.concrete(self.rv(a[0]))
        e = v.t[2] if isinstance(v.t, tuple) else v.t
        out = []
        for c in v.c:
            d = self.reg(e)
            self.op(f"redux.sync.{op}.{'s' if e == I32 else 'u'}32 {d}, {self.as_reg(c, e)}, 0xffffffff")
            out.append(d)
        return Val(v.t, out)

    def b_subgroupMin(self, a):
        return self.reduce(a, "min")

    def b_subgroupMax(self, a):
        return self.reduce(a, "max")

    # -- packed halves and lane exchange, beyond WGSL --------------------
    def packed(self, a, op):
        """Two half operations per word; scalars go to every component."""
        v = [self.concrete(self.rv(x)) for x in a]
        n = max(len(x.c) for x in v)
        out = []
        for i in range(n):
            d = self.reg(U32)
            r = [self.as_reg(x.c[i if len(x.c) > 1 else 0], U32) for x in v]
            self.op(f"{op} {d}, {', '.join(r)}")
            out.append(d)
        return Val(("vec", n, U32) if n > 1 else U32, out)

    def b_fmaHalf(self, a):
        return self.packed(a, "fma.rn.f16x2")

    def b_mulHalf(self, a):
        return self.packed(a, "mul.rn.f16x2")

    def b_addHalf(self, a):
        return self.packed(a, "add.rn.f16x2")

    def b_laneClock(self, a):
        """Shader clock, for measuring inside a kernel."""
        d = self.reg(U32)
        self.op(f"mov.u32 {d}, %clock")
        return Val(U32, [d])

    def b_laneSwap(self, a):
        """The value of the lane whose index differs in one constant bit."""
        v = self.concrete(self.rv(a[0]))
        bit = self.concrete(self.rv(a[1])).c[0]
        e = v.t[2] if isinstance(v.t, tuple) else v.t
        out = []
        for c in v.c:
            d = self.reg(e)
            self.op(f"shfl.sync.bfly.b32 {d}, {self.as_reg(c, e)}, {bit}, 31, 0xffffffff")
            out.append(d)
        return Val(v.t, out)

    # -- derivatives: lanes 4k..4k+3 hold one 2x2 pixel quad -------------
    def quad_lane(self, k):
        if self.quad is None:
            lane, base, mask = self.reg(U32), self.reg(U32), self.reg(U32)
            self.prologue += [
                f"\tmov.u32 {lane}, %laneid;",
                f"\tand.b32 {base}, {lane}, 28;",
                f"\tshl.b32 {mask}, 15, {base};",
            ]
            lanes = [base]
            for i in range(1, 4):
                r = self.reg(U32)
                self.prologue.append(f"\tor.b32 {r}, {base}, {i};")
                lanes.append(r)
            self.quad = (lane, lanes, mask)
        return self.quad[1][k]

    def shuffle(self, x, k):
        src = self.quad_lane(k)
        d = self.reg(F32)
        self.op(f"shfl.sync.idx.b32 {d}, {x}, {src}, 31, {self.quad[2]}")
        return d

    def fine_lanes(self, axis):
        """Quad lanes at both ends of this lane's own row or column."""
        key = "fine%d" % axis
        if key not in self.resources:
            self.quad_lane(0)
            lane = self.quad[0]
            lo, hi, bit = self.reg(U32), self.reg(U32), 1 if axis == 0 else 2
            self.prologue += [f"\tand.b32 {lo}, {lane}, {31 - bit};", f"\tor.b32 {hi}, {lane}, {bit};"]
            self.resources[key] = (lo, hi)
        return self.resources[key]

    def derivative(self, v, axis, fine=None):
        out = []
        if self.opt.fine if fine is None else fine:
            lo, hi = self.fine_lanes(axis)
            for x in v.c:
                if not is_reg(x):
                    out.append(0.0)
                    continue
                a, b = self.reg(F32), self.reg(F32)
                for d, src in ((a, lo), (b, hi)):
                    self.op(f"shfl.sync.idx.b32 {d}, {x}, {src}, 31, {self.quad[2]}")
                out.append(self.sub(F32, b, a))
            return Val(v.t, out)
        for x in v.c:
            if not is_reg(x):
                out.append(0.0)
                continue
            out.append(self.sub(F32, self.shuffle(x, 1 if axis == 0 else 2), self.shuffle(x, 0)))
        return Val(v.t, out)

    def b_dpdx(self, a):
        return self.derivative(self.fargs(a)[0], 0)

    def b_dpdy(self, a):
        return self.derivative(self.fargs(a)[0], 1)

    # -- textures --------------------------------------------------------
    def tex(self, e):
        t = self.ev(e)
        if not isinstance(t, Texture):
            raise TypeError("texture expected")
        return t

    def texel(self, t, xy):
        width = 4 if t.kind == "f32" else 8
        base = self.param(t.name, 8, "image")
        x, y = xy.c
        w = self.param(t.name + "_w", 4, "width")
        i = self.add(I32, self.mul(I32, y, w), x)
        if not is_reg(i):
            return f"[{base}+{i * width}]", width
        d = self.reg("rd")
        self.op(f"mad.wide.s32 {d}, {i}, {width}, {base}")
        return f"[{d}]", width

    def b_textureLoad(self, a):
        t = self.tex(a[0])
        at, width = self.texel(t, self.concrete(self.rv(a[1])))
        self.m_ro = True
        if width == 4:
            d = self.reg(F32)
            self.op(f"ld.global.nc.f32 {d}, {at}")
            if self.m.resolve(self.m.globals[t.name][2]) == "texture_depth_2d":
                return Val(F32, [d])
            return Val(("vec", 4, F32), [d, 0.0, 0.0, 1.0])
        h = [self.reg("h") for _ in range(4)]
        self.op(f"ld.global.nc.v4.b16 {{{', '.join(h)}}}, {at}")
        return Val(("vec", 4, F32), [self.from_half(x) for x in h])

    def b_textureStore(self, a):
        t = self.tex(a[0])
        at, width = self.texel(t, self.concrete(self.rv(a[1])))
        v = self.fargs([a[2]])[0]
        if width == 4:
            self.op(f"st.global.f32 {at}, {self.as_reg(v.c[0], F32)}")
        else:
            self.op(f"st.global.v4.b16 {at}, {{{', '.join(self.pixel_half(x) for x in v.c)}}}")

    def b_textureDimensions(self, a):
        t = self.tex(a[0])
        return Val(("vec", 2, U32), [self.param(t.name + "_w", 4, "width"), self.param(t.name + "_h", 4, "height")])

    def sample(self, t, uv, tail="", op="tex.2d"):
        h = self.param(t.name + "_t", 8, "texture")
        out = [self.reg(F32) for _ in range(4)]
        u, v = (self.as_reg(x, F32) for x in uv.c)
        self.op(f"{op}.v4.f32.f32 {{{', '.join(out)}}}, [{h}, {{{u}, {v}}}]{tail}")
        return Val(("vec", 4, F32), out)

    def b_textureSampleLevel(self, a):
        t = self.tex(a[0])
        uv, lod = self.fargs(a[2:4])
        if t.kind == "sampled":
            return self.sample(t, uv, ", " + self.as_reg(lod.c[0], F32), "tex.level.2d")
        return self.sample(t, uv)

    def grad_sample(self, t, uv, dx, dy):
        a = [self.as_reg(x, F32) for x in dx.c]
        b = [self.as_reg(x, F32) for x in dy.c]
        return self.sample(t, uv, f", {{{a[0]}, {a[1]}}}, {{{b[0]}, {b[1]}}}", "tex.grad.2d")

    def b_textureSampleGrad(self, a):
        t = self.tex(a[0])
        uv, dx, dy = self.fargs(a[2:5])
        return self.grad_sample(t, uv, dx, dy)

    def b_textureSampleBiasGrad(self, a):
        """Explicit gradients with the LOD bias held by the sampler.

        Scaling the gradients instead would shorten the anisotropic footprint.
        """
        t = self.tex(a[0])
        uv, bias, dx, dy = self.fargs(a[2:6])
        self.bias[t.name] = float(bias.c[0])
        return self.grad_sample(Texture(t.name + "_bias", t.kind), uv, dx, dy)

    def b_textureSampleCompareLevel(self, a):
        """2x2 percentage-closer lookup in a linear f32 depth buffer."""
        t = self.tex(a[0])
        uv, ref = self.fargs(a[2:4])
        w, h = self.param(t.name + "_w", 4, "width"), self.param(t.name + "_h", 4, "height")
        base = self.param(t.name, 8, "image")
        cell, frac = [], []
        for x, n in zip(uv.c, (w, h)):
            p = self.sub(F32, self.mul(F32, x, self.convert(n, U32, F32)), 0.5)
            lo = self.unary_op("floor", p)
            frac.append(self.sub(F32, p, lo))
            i = self.convert(lo, F32, I32)
            top = self.sub(I32, n, 1)
            cell.append([self.minmax(I32, self.minmax(I32, self.add(I32, i, k), 0, "max"), top, "min") for k in (0, 1)])
        lit = []
        for j in (0, 1):
            for i in (0, 1):
                at = self.add(I32, self.mul(I32, cell[1][j], w), cell[0][i])
                d, z = self.reg("rd"), self.reg(F32)
                self.op(f"mad.wide.s32 {d}, {at}, 4, {base}")
                self.op(f"ld.global.nc.f32 {z}, [{d}]")
                lit.append(self.pick(F32, self.compare(F32, "<=", ref.c[0], z), 1.0, 0.0))
        lerp = lambda p, q, s: self.add(F32, p, self.mul(F32, s, self.sub(F32, q, p)))
        return Val(F32, [lerp(lerp(lit[0], lit[1], frac[0]), lerp(lit[2], lit[3], frac[0]), frac[1])])


# ---------------------------------------------------------------------------
HEADER = ".version 9.0\n.target sm_121\n.address_size 64\n\n"


def finish(g, name, block):
    """Assemble a kernel from an emitted body."""
    params, heads = [], []
    uniform = g.params.pop("@uniform", None)
    if uniform:
        heads.append(f".param .align 16 .b8 {uniform[0]}[{uniform[1]}]")
        params.append((uniform[0], uniform[1], "uniform"))
    for n, (size, kind) in sorted(g.params.items(), key=lambda kv: (-kv[1][0], kv[0])):
        heads.append(f".param .{'u64' if size == 8 else 'u32'} {n}")
        params.append((n, size, kind))
    text = HEADER + g.table_text()
    seen = {}

    def gather(funcs):
        for key, (body, _, inner) in funcs.items():
            gather(inner)
            seen.setdefault(key, body)

    gather(g.funcs)
    text += "\n".join(seen.values())
    text += f"\n.visible .entry {name} (\n\t" + ",\n\t".join(heads) + "\n)\n{\n" + g.registers()
    for sname, t in g.shared.items():
        text += f"\t.shared .align 16 .b8 {sname}[{g.m.size(t)}];\n"
    text += "\n".join(g.prologue) + "\n" + "\n".join(g.finished()) + "\n}\n"
    return Kernel(name, text, params, block, None)


def compute_kernel(mod, entry, name=None):
    fn = mod.fns[entry]
    size = [int(mod.const_eval(x)) for x in fn[5]["workgroup_size"]] + [1, 1]
    size = size[:3]
    g = Gen(mod, name or entry)
    scope = {}
    axes = "xyz"

    def special(what, kind=U32):
        r = g.reg(U32)
        g.prologue.append(f"\tmov.u32 {r}, {what};")
        return r

    cache = {}

    def sreg(what):
        if what not in cache:
            cache[what] = special(what)
        return cache[what]

    def global_id(k):
        if "g%d" % k not in cache:
            r = g.reg(U32)
            t, c = sreg("%tid." + axes[k]), sreg("%ctaid." + axes[k])
            g.prologue.append(f"\tmad.lo.u32 {r}, {c}, {size[k]}, {t};")
            cache["g%d" % k] = r
        return cache["g%d" % k]

    # Hardware lanes run along x in a 2D block, which breaks quads. Launch
    # screen tiles as 128 threads and map them to pixels here.
    tiled = tuple(size) == (*TILE, 1)
    if tiled:
        g.g_xy = tile_coords(g)
    for pname, pt, at in fn[2]:
        b = at["builtin"][0][1]
        if tiled and b == "global_invocation_id":
            v = Val(("vec", 3, U32), [*g.g_xy, 0])
        elif b == "global_invocation_id":
            v = Val(("vec", 3, U32), [global_id(k) for k in range(3)])
        elif b == "local_invocation_id":
            v = Val(("vec", 3, U32), [sreg("%tid." + a) for a in axes])
        elif b == "workgroup_id":
            v = Val(("vec", 3, U32), [sreg("%ctaid." + a) for a in axes])
        elif b == "local_invocation_index":
            v = Val(U32, [sreg("%tid.x")])
        else:
            raise NotImplementedError(b)
        scope[pname] = v
    g.scopes.append(scope)
    g.fn_exit = g.label("exit")
    g.run(fn[4])
    g.place(g.fn_exit)
    g.op("ret")
    return finish(g, name or entry, (TILE[0] * TILE[1], 1, 1) if tiled else tuple(size))


TILE = (16, 8)  # 128 threads, each warp an 8x4 block in Morton order


def tile_coords(g):
    """Pixel coordinates of this thread: lanes 4k..4k+3 form a 2x2 quad."""
    r = [g.reg(U32) for _ in range(9)]
    g.prologue += [f"\t{x};" for x in (
        f"mov.u32 {r[0]}, %tid.x",
        # lane bits: x0 y0 x1 y1 x2, warp bits: x3 y2
        f"and.b32 {r[1]}, {r[0]}, 1",
        f"bfe.u32 {r[2]}, {r[0]}, 2, 1", f"bfi.b32 {r[1]}, {r[2]}, {r[1]}, 1, 1",
        f"bfe.u32 {r[2]}, {r[0]}, 4, 2", f"bfi.b32 {r[1]}, {r[2]}, {r[1]}, 2, 2",
        f"bfe.u32 {r[3]}, {r[0]}, 1, 1",
        f"bfe.u32 {r[4]}, {r[0]}, 3, 1", f"bfi.b32 {r[3]}, {r[4]}, {r[3]}, 1, 1",
        f"bfe.u32 {r[4]}, {r[0]}, 6, 1", f"bfi.b32 {r[3]}, {r[4]}, {r[3]}, 2, 1",
        f"mov.u32 {r[5]}, %ctaid.x", f"mov.u32 {r[6]}, %ctaid.y",
        f"mad.lo.u32 {r[7]}, {r[5]}, {TILE[0]}, {r[1]}",
        f"mad.lo.u32 {r[8]}, {r[6]}, {TILE[1]}, {r[3]}",
    )]
    return r[7], r[8]


def pixel_header(g):
    """Pixel coordinates for this thread and a bounds check."""
    w, h = g.param("out_w", 4, "width"), g.param("out_h", 4, "height")
    x, y = tile_coords(g)
    p = [g.reg(BOOL) for _ in range(3)]
    g.prologue += [f"\tsetp.ge.u32 {p[0]}, {x}, {w};", f"\tsetp.ge.u32 {p[1]}, {y}, {h};",
                   f"\tor.pred {p[2]}, {p[0]}, {p[1]};"]
    return x, y, p[2], w


def fragment_kernel(mod, entry, name=None, target="half4"):
    """Full-screen pass: one thread per pixel of the target."""
    fn = mod.fns[entry]
    g = Gen(mod, name or entry)
    x, y, outside, w = pixel_header(g)
    end = g.label("skip")
    g.op(f"@{outside} bra {end}")
    fx = g.add(F32, g.convert(x, U32, F32), 0.5)
    fy = g.add(F32, g.convert(y, U32, F32), 0.5)
    pname = fn[2][0][0]
    g.scopes.append({"$pixel": Val(("vec", 4, F32), [fx, fy, 0.0, 1.0])})
    v = g.call_inline(entry, [("id", "$pixel")])
    out = g.param("out", 8, "image")
    i = g.add(U32, g.mul(U32, y, w), x)
    d = g.reg("rd")
    width = {"half4": 8, "f32": 4, "bgra8": 4}[target]
    g.op(f"mad.wide.u32 {d}, {i}, {width}, {out}")
    if target == "half4":
        g.op(f"st.global.v4.b16 [{d}], {{{', '.join(g.pixel_half(c) for c in v.c)}}}")
    elif target == "bgra8":
        g.scopes.append({"$c": Val(("vec", 4, F32), [v.c[2], v.c[1], v.c[0], v.c[3]])})
        word = g.b_pack4x8unorm([("id", "$c")])
        g.op(f"st.global.b32 [{d}], {g.as_reg(word.c[0], U32)}")
    g.place(end)
    g.op("ret")
    return finish(g, name or entry, (TILE[0] * TILE[1], 1, 1))


# -- ray generation programs ---------------------------------------------
# Every program reads one launch block with fixed offsets, so a frame needs
# a single upload for all of them.
LAUNCH_BYTES = 1536


class LaunchLayout:
    def __init__(self, uniform_bytes=672):
        self.offsets, self.kinds, self.at = {}, {}, uniform_bytes

    def slot(self, name, size, kind):
        if name not in self.offsets:
            self.offsets[name], self.kinds[name] = self.at, (size, kind)
            self.at += 8
            assert self.at <= LAUNCH_BYTES
        return self.offsets[name]


def traverse(g, handle, o, d, near, far, mask, flags):
    """Emit one hardware traversal and return the hit predicate."""
    far = g.minmax(F32, far, near, "max")
    a = [g.as_reg(x, F32) for x in (*o, *d, near, far)]
    junk = [g.reg(U32) for _ in range(32)]
    zero = g.reg(U32)
    g.op(f"mov.b32 {zero}, 0")
    t0, t1, m, fl = (g.reg(U32) for _ in range(4))
    time = g.reg(F32)
    g.op(f"mov.f32 {time}, 0f00000000")
    g.op(f"mov.b32 {m}, {mask}")
    g.op(f"mov.b32 {fl}, {flags}")
    args = [zero, handle, *a, time, m, fl, zero, zero, zero, zero] + [zero] * 32
    g.op(f"call ({', '.join(junk)}), _optix_hitobject_traverse, ({', '.join(args)})")
    r = g.reg(U32)
    g.op(f"call ({r}), _optix_hitobject_is_hit, ()")
    return g.compare(U32, "!=", r, 0)


def hit_word(g, name):
    r = g.reg(U32)
    g.op(f"call ({r}), _optix_hitobject_get_{name}, ()")
    return r


def hit_corners(g):
    """Address of the three vertex ids of the hit triangle."""
    first, prim = hit_word(g, "instance_id"), hit_word(g, "primitive_idx")
    tri = g.add(U32, g.bitop(U32, "&", first, 0x3ffff), prim)
    d = g.reg("rd")
    g.op(f"mad.wide.u32 {d}, {tri}, 12, {g.param('corners', 8, 'buffer')}")
    return d


def rt_range_hit(g, args):
    """Hardware version of rangeHit(origin, dir, limit, anyHit)."""
    o = g.call("eyeCentered", args[:1])
    d, limit, any_hit = (g.concrete(g.rv(a)) for a in args[1:])
    first = any_hit.c[0]
    assert not is_reg(first), "anyHit must be constant"
    hit = traverse(g, g.param("sceneBvh", 8, "handle"), o.c, d.c, 0.001, limit.c[0], 1, 1 | (4 | 8 if first else 8))
    t = ("struct", "SurfaceHit")
    if first:
        one = g.pick(U32, hit, 1, 0)
        return Val(t, [limit.c[0], one, one, one, 0.0, 0.0, 0.0])
    out = [g.reg(F32)] + [g.reg(U32) for _ in range(3)] + [g.reg(F32) for _ in range(3)]
    kinds = [F32, U32, U32, U32, F32, F32, F32]
    for r, x, k in zip(out, [limit.c[0], 0, 0, 0, 0.0, 0.0, 0.0], kinds):
        g.move(r, x, k)
    miss = g.label("miss")
    g.op(f"@!{hit} bra {miss}")
    g.op(f"call ({out[0]}), _optix_hitobject_get_ray_tmax, ()")
    g.op(f"call ({out[5]}, {out[6]}), _optix_hitobject_get_triangle_barycentrics, ()")
    at = hit_corners(g)
    for k in range(3):
        g.op(f"ld.global.nc.u32 {out[1 + k]}, [{at}+{4 * k}]")
    g.op(f"sub.f32 {out[4]}, 0f3F800000, {out[5]}")
    g.op(f"sub.f32 {out[4]}, {out[4]}, {out[6]}")
    g.place(miss)
    return Val(t, out)


def or_nothing(name):
    """Inline a fragment stage; discard returns zero, which blends to no change."""
    def hook(g, args):
        t = ("vec", 4, F32)
        slot = g.new_var(t)
        saved, g.discard_label = g.discard_label, g.label("discard")
        for r in slot.regs:
            g.move(r, 0.0, F32)
        g.store(slot, g.call_inline(name, args))
        g.place(g.discard_label)
        g.discard_label = saved
        return Val(t, [g.copy(r, F32) for r in slot.regs])
    return hook


def rt_depth(handle):
    """Distance along the ray to the nearest triangle, or -1."""
    def hook(g, args):
        o, d, near, far = (g.concrete(g.rv(a)) for a in args)
        hit = traverse(g, g.param(handle, 8, "handle"), o.c, d.c, near.c[0], far.c[0], 1, 1 | 8)
        t = g.reg(F32)
        g.op(f"call ({t}), _optix_hitobject_get_ray_tmax, ()")
        return Val(F32, [g.pick(F32, hit, t, -1.0)])
    return hook


def rt_nearest(handle, instanced=True):
    """primary.wgsl: global index of the nearest triangle."""
    def hook(g, args):
        o = g.call("eyeCentered", args[:1]) if instanced else g.concrete(g.rv(args[0]))
        d, near, far = (g.concrete(g.rv(a)) for a in args[1:])
        return Val(U32, sight(g, handle, o.c, d.c, near.c[0], far.c[0], 1, instanced).c[:1])
    return hook


def rt_sight(g, args):
    """frame.wgsl: what a ray from the eye meets, viewmodel included."""
    d, near, far = (g.concrete(g.rv(a)) for a in args)
    return sight(g, "sceneBvh", [0.0] * 3, d.c, near.c[0], far.c[0], 3, True)


def sight(g, handle, o, d, near, far, mask, instanced):
    """Triangle, ray distance bits and object id + 1 of the nearest hit.

    Instance ids hold the first triangle of an object and the object. A bare
    geometry structure reports ~0 there, and the viewmodel is object 0,
    starting at triangle 0.
    """
    hit = traverse(g, g.param(handle, 8, "handle"), o, d, near, far, mask, 1 | 8)
    out = [g.reg(U32) for _ in range(3)]
    for r, x in zip(out, (0xffffffff, 0, 0)):
        g.op(f"mov.b32 {r}, {x}")
    miss = g.label("miss")
    g.op(f"@!{hit} bra {miss}")
    t = g.reg(F32)
    g.op(f"call ({t}), _optix_hitobject_get_ray_tmax, ()")
    g.op(f"mov.b32 {out[1]}, {t}")
    if instanced:
        tag, first = hit_word(g, "instance_id"), g.reg(U32)
        g.op(f"and.b32 {first}, {tag}, 0x3ffff")
        g.op(f"add.u32 {out[0]}, {first}, {hit_word(g, 'primitive_idx')}")
        g.op(f"shr.u32 {out[2]}, {tag}, 18")
        g.op(f"add.u32 {out[2]}, {out[2]}, 1")
    else:
        g.op(f"mov.b32 {out[0]}, {hit_word(g, 'primitive_idx')}")
        g.op(f"mov.b32 {out[2]}, 1")
    g.place(miss)
    return Val(("vec", 3, U32), out)


def quad_read(g, args):
    x, k = (g.concrete(g.rv(a)) for a in args)
    x, k = g.as_reg(x.c[0], U32), k.c[0]
    if is_reg(k):
        base = g.quad_lane(0)
        src = g.reg(U32)
        g.op(f"add.u32 {src}, {base}, {k}")
    else:
        src = g.quad_lane(int(k))
    d = g.reg(U32)
    g.op(f"shfl.sync.idx.b32 {d}, {x}, {src}, 31, {g.quad[2]}")
    return Val(U32, [d])


def raygen(mod, entry, layout, name=None):
    """Compile a compute or full-screen entry as an OptiX ray generation program."""
    fn = mod.fns[entry]
    g = Gen(mod, name or entry)
    pixel = "workgroup_size" not in fn[5]
    index = []
    for a in "xyz":
        r = g.reg(U32)
        g.prologue.append(f"\tcall ({r}), _optix_get_launch_index_{a}, ();")
        index.append(r)
    if pixel:
        x, y, _ = index
        g.scopes.append({"$pixel": Val(("vec", 4, F32), [g.add(F32, g.convert(k, U32, F32), 0.5) for k in (x, y)] + [0.0, 1.0])})
        v = g.call_inline(entry, [("id", "$pixel")])
        w, out = g.param("out_w", 4, "width"), g.param("out", 8, "image")
        i = g.add(U32, g.mul(U32, y, w), x)
        d = g.reg("rd")
        g.op(f"mad.wide.u32 {d}, {i}, 8, {out}")
        g.op(f"st.global.v4.b16 [{d}], {{{', '.join(g.pixel_half(c) for c in v.c)}}}")
    else:
        g.scopes.append({p: Val(("vec", 3, U32), index) for p, _, _ in fn[2]})
        g.fn_exit = g.label("exit")
        g.run(fn[4])
        g.place(g.fn_exit)
    g.op("ret")
    return finish_raygen(g, "__raygen__" + (name or entry), layout)


def finish_raygen(g, name, layout):
    uniform = g.params.pop("@uniform", None)
    where = {}
    for n, (size, kind) in g.params.items():
        where[n] = layout.slot(n, size, kind)

    def fix(line):
        if uniform and line.endswith(f", {uniform[0]};") and "mov.b64" in line:
            return line.replace(f", {uniform[0]};", ", params;")
        line = re.sub(r"ld\.param\.(.*\[%rd)", r"ld.const.\1", line)
        m = re.match(r"(\t(?:@!?%p\d+ )?)ld\.param\.(\S+) (.*), \[(\w+)(?:\+(\d+))?\];$", line)
        if not m or m[4] == "rv":
            return line
        base = 0 if uniform and m[4] == uniform[0] else where[m[4]]
        return f"{m[1]}ld.const.{m[2]} {m[3]}, [params+{base + int(m[5] or 0)}];"

    assert not g.shared and not g.funcs, "not allowed in a ray program"
    text = HEADER + f".visible .const .align 16 .b8 params[{LAUNCH_BYTES}];\n" + g.table_text()
    text += f"\n.visible .entry {name} (\n)\n{{\n" + g.registers()
    text += "\n".join(map(fix, g.prologue + g.finished())) + "\n}\n"
    return Kernel(name, text, list(where), (1, 1, 1), None)

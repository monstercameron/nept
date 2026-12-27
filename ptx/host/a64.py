"""AArch64 machine words and a Windows ARM64 PE32+ image, from nothing.

Every instruction is encoded here by hand: no compiler, assembler, linker or
runtime library takes part. Each word keeps its own mnemonic, which becomes
the comment beside it in the .hex source and lets host/check_a64.py compare
the encodings with an independent disassembler.
"""
import struct

M64 = (1 << 64) - 1


class Reg:
    def __init__(self, kind, n, name=None):
        self.kind, self.n, self.name = kind, n, name or f"{kind}{n}"

    def __repr__(self):
        return self.name


X = [Reg("x", i) for i in range(31)]
W = [Reg("w", i) for i in range(31)]
S = [Reg("s", i) for i in range(32)]
D = [Reg("d", i) for i in range(32)]
Q = [Reg("q", i) for i in range(32)]
xzr, wzr, sp = Reg("x", 31, "xzr"), Reg("w", 31, "wzr"), Reg("x", 31, "sp")
fp, lr = X[29], X[30]
CONDS = "eq ne hs lo mi pl vs vc hi ls ge lt gt le al".split()


def cond(c):
    return CONDS.index({"cs": "hs", "cc": "lo"}.get(c, c))


def w(r):
    return wzr if r.n == 31 else W[r.n]


def logical_immediate(v, bits):
    """Encode a repeated, rotated run of ones as N:immr:imms."""
    v &= (1 << bits) - 1
    assert v not in (0, (1 << bits) - 1), "not a logical immediate"
    size = bits
    while size > 2 and v & ((1 << size // 2) - 1) == v >> size // 2 & ((1 << size // 2) - 1) and \
            all(v >> k & ((1 << size // 2) - 1) == v & ((1 << size // 2) - 1) for k in range(0, bits, size // 2)):
        size //= 2
    e = v & ((1 << size) - 1)
    ones = bin(e).count("1")
    run = (1 << ones) - 1
    for r in range(size):
        if (run >> r | run << size - r) & ((1 << size) - 1) == e:
            imms = (~(size * 2 - 1) & 0x3f) | (ones - 1) if size < 64 else ones - 1
            return (size == 64) << 12 | r << 6 | imms & 0x3f
    raise ValueError(f"{v:#x} is not a logical immediate")


class Label:
    def __init__(self, name):
        self.name, self.at = name, None


class Asm:
    """A growing code section followed by its constants."""

    def __init__(self):
        self.words, self.text, self.fix, self.marks, self.pool = [], [], [], {}, []

    # -- layout ------------------------------------------------------------
    def emit(self, word, text):
        self.words.append(word & 0xffffffff)
        self.text.append(text)

    def label(self, name="L"):
        return Label(name)

    def put(self, l):
        if isinstance(l, str):
            l = Label(l)
        assert l.at is None, l.name
        l.at = 4 * len(self.words)
        self.marks.setdefault(l.at, []).append(l.name)
        return l

    def data(self, payload, name="data", align=16):
        """Constant bytes placed after the code."""
        l = Label(name)
        self.pool.append((l, payload if isinstance(payload, bytes) else payload.encode() + b"\0", align))
        return l

    def finish(self):
        """Resolve branches; returns (code + constants, size of the code)."""
        size = 4 * len(self.words)
        tail = b""
        for l, b, align in self.pool:
            tail += b"\0" * (-(size + len(tail)) % align)
            l.at = size + len(tail)
            tail += b
        for at, l, kind in self.fix:
            d = l.at - 4 * at
            if kind == "adr":
                v = (d & 3) << 29 | (d >> 2 & 0x7ffff) << 5
                assert -1 << 20 <= d < 1 << 20
            else:
                bits, shift = {"b26": (26, 0), "b19": (19, 5), "b14": (14, 5)}[kind]
                assert -1 << bits - 1 <= d >> 2 < 1 << bits - 1, "branch too far"
                v = (d >> 2 & (1 << bits) - 1) << shift
            self.words[at] |= v
        return struct.pack(f"<{len(self.words)}I", *self.words) + tail, size

    def _to(self, word, l, kind, text):
        self.fix.append((len(self.words), l, kind))
        self.emit(word, f"{text} <{l.name}>")

    # -- moves -------------------------------------------------------------
    def mov(self, d, v):
        """Register, or any 64-bit constant in the fewest words."""
        sf = (d.kind == "x") << 31
        if isinstance(v, Reg):
            if "sp" in (d.name, v.name):
                return self.emit(sf | 0x11000000 | v.n << 5 | d.n, f"mov {d}, {v}")
            return self.emit(sf | 0x2A0003E0 | v.n << 16 | d.n, f"mov {d}, {v}")
        parts = 4 if sf else 2
        v &= (1 << 16 * parts) - 1
        half = [v >> 16 * k & 0xffff for k in range(parts)]
        inverse = half.count(0xffff) > half.count(0)
        skip = 0xffff if inverse else 0
        todo = [k for k in range(parts) if half[k] != skip] or [0]
        for n, k in enumerate(todo):
            if n:
                self.emit(sf | 0x72800000 | k << 21 | half[k] << 5 | d.n, f"movk {d}, #{half[k]:#x}" + (f", lsl #{16 * k}" if k else ""))
            else:
                imm = half[k] ^ 0xffff if inverse else half[k]
                shown = ~(imm << 16 * k) if inverse else imm << 16 * k
                self.emit(sf | (0x12800000 if inverse else 0x52800000) | k << 21 | imm << 5 | d.n, f"mov {d}, #{shown}")

    def adr(self, d, l):
        self._to(0x10000000 | d.n, l, "adr", f"adr {d},")

    # -- integer -----------------------------------------------------------
    def _addsub(self, name, d, n, m, op, s, shift=0):
        sf = (n.kind == "x") << 31
        base = sf | op << 30 | s << 29 | n.n << 5 | d.n
        head = f"{name} {n}," if name in ("cmp", "cmn") else f"{name} {d}, {n},"
        if isinstance(m, Reg):
            if "sp" in (d.name, n.name):
                return self.emit(base | 0x0B206000 | m.n << 16 | shift << 10, f"{head} {m}" + (f", lsl #{shift}" if shift else ""))
            return self.emit(base | 0x0B000000 | m.n << 16 | shift << 10, f"{head} {m}" + (f", lsl #{shift}" if shift else ""))
        assert 0 <= m < 1 << 24 and (m < 4096 or not m & 4095), m
        if m >= 4096:
            return self.emit(base | 0x11400000 | m >> 12 << 10, f"{head} #{m >> 12}, lsl #12")
        self.emit(base | 0x11000000 | m << 10, f"{head} #{m}")

    def add(self, d, n, m, lsl=0):
        if isinstance(m, int) and m < 0:
            return self.sub(d, n, -m)
        if isinstance(m, int) and m >= 4096 and m & 4095:
            self._addsub("add", d, n, m & ~4095, 0, 0)
            return self._addsub("add", d, d, m & 4095, 0, 0)
        self._addsub("add", d, n, m, 0, 0, lsl)

    def sub(self, d, n, m, lsl=0):
        self._addsub("sub", d, n, m, 1, 0, lsl)

    def subs(self, d, n, m, lsl=0):
        self._addsub("subs", d, n, m, 1, 1, lsl)

    def cmp(self, n, m, lsl=0):
        self._addsub("cmp", wzr, n, m, 1, 1, lsl)

    def _logic(self, name, opc, d, n, m, lsl=0):
        sf = (n.kind == "x") << 31
        base = sf | opc << 29 | n.n << 5 | d.n
        head = f"tst {n}," if name == "tst" else f"{name} {d}, {n},"
        if isinstance(m, Reg):
            self.emit(base | 0x0A000000 | m.n << 16 | lsl << 10, f"{head} {m}" + (f", lsl #{lsl}" if lsl else ""))
        else:
            self.emit(base | 0x12000000 | logical_immediate(m, 64 if sf else 32) << 10, f"{head} #{m:#x}")

    def and_(self, d, n, m, lsl=0): self._logic("and", 0, d, n, m, lsl)
    def orr(self, d, n, m, lsl=0): self._logic("orr", 1, d, n, m, lsl)
    def eor(self, d, n, m, lsl=0): self._logic("eor", 2, d, n, m, lsl)
    def tst(self, n, m): self._logic("tst", 3, wzr, n, m)

    def _bitfield(self, d, n, r, s, text, signed=False):
        sf = d.kind == "x"
        self.emit(sf << 31 | sf << 22 | (0x13000000 if signed else 0x53000000) | r << 16 | s << 10 | n.n << 5 | d.n, text)

    def lsl(self, d, n, k):
        b = 64 if d.kind == "x" else 32
        self._bitfield(d, n, -k % b, b - 1 - k, f"lsl {d}, {n}, #{k}")

    def lsr(self, d, n, k):
        self._bitfield(d, n, k, 63 if d.kind == "x" else 31, f"lsr {d}, {n}, #{k}")

    def asr(self, d, n, k):
        self._bitfield(d, n, k, 63 if d.kind == "x" else 31, f"asr {d}, {n}, #{k}", True)

    def ubfx(self, d, n, at, width):
        self._bitfield(d, n, at, at + width - 1, f"ubfx {d}, {n}, #{at}, #{width}")

    def sxtw(self, d, n):
        self._bitfield(d, n, 0, 31, f"sxtw {d}, {w(n)}", True)

    def _three(self, word, name, d, n, m):
        self.emit((d.kind == "x") << 31 | word | m.n << 16 | n.n << 5 | d.n, f"{name} {d}, {n}, {m}")

    def lslv(self, d, n, m): self._three(0x1AC02000, "lsl", d, n, m)
    def lsrv(self, d, n, m): self._three(0x1AC02400, "lsr", d, n, m)
    def udiv(self, d, n, m): self._three(0x1AC00800, "udiv", d, n, m)
    def sdiv(self, d, n, m): self._three(0x1AC00C00, "sdiv", d, n, m)
    def mul(self, d, n, m): self._three(0x1B007C00, "mul", d, n, m)

    def madd(self, d, n, m, a):
        self.emit((d.kind == "x") << 31 | 0x1B000000 | m.n << 16 | a.n << 10 | n.n << 5 | d.n, f"madd {d}, {n}, {m}, {a}")

    def msub(self, d, n, m, a):
        self.emit((d.kind == "x") << 31 | 0x1B008000 | m.n << 16 | a.n << 10 | n.n << 5 | d.n, f"msub {d}, {n}, {m}, {a}")

    def csel(self, d, n, m, c):
        self.emit((d.kind == "x") << 31 | 0x1A800000 | m.n << 16 | cond(c) << 12 | n.n << 5 | d.n, f"csel {d}, {n}, {m}, {c}")

    def cset(self, d, c):
        self.emit((d.kind == "x") << 31 | 0x1A9F07E0 | (cond(c) ^ 1) << 12 | d.n, f"cset {d}, {c}")

    # -- memory ------------------------------------------------------------
    KIND = dict(b=(0, 0, 0), h=(1, 0, 1), w=(2, 0, 2), x=(3, 0, 3), s=(2, 1, 2), d=(3, 1, 3), q=(0, 1, 4))

    def _mem(self, load, r, n, at=0, size=None, index=None, scaled=False, mode=None):
        size, v, log = self.KIND[size or r.kind]
        opc = load | (2 if log == 4 else 0)
        base = size << 30 | v << 26 | opc << 22 | n.n << 5 | r.n
        name = ("ldr" if load else "str") + {0: "b", 1: "h"}.get(log, "")
        if index is not None:
            text = f"[{n}, {index}" + (f", lsl #{log}]" if scaled else "]")
            return self.emit(base | 0x38206800 | index.n << 16 | scaled << 12, f"{name} {r}, {text}")
        if mode:
            assert -256 <= at < 256
            text = f"[{n}], #{at}" if mode == "post" else f"[{n}, #{at}]!"
            return self.emit(base | (0x38000400 if mode == "post" else 0x38000C00) | (at & 511) << 12, f"{name} {r}, {text}")
        text = f"[{n}, #{at}]" if at else f"[{n}]"
        if at & (1 << log) - 1 or at < 0:
            assert -256 <= at < 256
            return self.emit(base | 0x38000000 | (at & 511) << 12, f"{name.replace('dr', 'dur').replace('tr', 'tur')} {r}, {text}")
        assert at >> log < 4096, at
        self.emit(base | 0x39000000 | at >> log << 10, f"{name} {r}, {text}")

    def ldr(self, r, n, at=0, **k): self._mem(1, r, n, at, **k)
    def str(self, r, n, at=0, **k): self._mem(0, r, n, at, **k)
    def ldrb(self, r, n, at=0, **k): self._mem(1, r, n, at, size="b", **k)
    def strb(self, r, n, at=0, **k): self._mem(0, r, n, at, size="b", **k)
    def ldrh(self, r, n, at=0, **k): self._mem(1, r, n, at, size="h", **k)
    def strh(self, r, n, at=0, **k): self._mem(0, r, n, at, size="h", **k)

    def _pair(self, load, a, b, n, at, mode):
        base, scale = dict(x=(0xA8000000, 8), w=(0x28000000, 4), q=(0xAC000000, 16), d=(0x6C000000, 8), s=(0x2C000000, 4))[a.kind]
        k = {None: 2, "post": 1, "pre": 3, "nt": 0}[mode]
        assert not at % scale and -64 <= at // scale < 64, at
        name = ("ldp" if load else "stp") if mode != "nt" else ("ldnp" if load else "stnp")
        text = f"[{n}], #{at}" if mode == "post" else f"[{n}, #{at}]!" if mode == "pre" else f"[{n}, #{at}]" if at else f"[{n}]"
        self.emit(base | k << 23 | load << 22 | (at // scale & 127) << 15 | b.n << 10 | n.n << 5 | a.n, f"{name} {a}, {b}, {text}")

    def ldp(self, a, b, n, at=0, mode=None): self._pair(1, a, b, n, at, mode)
    def stp(self, a, b, n, at=0, mode=None): self._pair(0, a, b, n, at, mode)

    # -- control -----------------------------------------------------------
    def b(self, l, c=None):
        if c:
            return self._to(0x54000000 | cond(c), l, "b19", f"b.{c}")
        self._to(0x14000000, l, "b26", "b")

    def bl(self, l): self._to(0x94000000, l, "b26", "bl")
    def br(self, r): self.emit(0xD61F0000 | r.n << 5, f"br {r}")
    def blr(self, r): self.emit(0xD63F0000 | r.n << 5, f"blr {r}")
    def ret(self): self.emit(0xD65F03C0, "ret")
    def cbz(self, r, l): self._to((r.kind == "x") << 31 | 0x34000000 | r.n, l, "b19", f"cbz {r},")
    def cbnz(self, r, l): self._to((r.kind == "x") << 31 | 0x35000000 | r.n, l, "b19", f"cbnz {r},")

    def tbz(self, r, bit, l, on=0):
        shown = r if r.kind == "x" and bit > 31 else w(r)
        self._to(bit >> 5 << 31 | 0x36000000 | on << 24 | (bit & 31) << 19 | r.n, l, "b14", f"tb{'n' * on}z {shown}, #{bit},")

    def tbnz(self, r, bit, l): self.tbz(r, bit, l, 1)
    def brk(self, k=0): self.emit(0xD4200000 | k << 5, f"brk #{k:#x}")
    def dmb(self): self.emit(0xD5033BBF, "dmb ish")

    # -- floating point ----------------------------------------------------
    def _fp(self, word, name, d, *r):
        word |= (d.kind == "d") << 22 | d.n | r[0].n << 5
        if len(r) > 1:
            word |= r[1].n << 16
        if len(r) > 2:
            word |= r[2].n << 10
        self.emit(word, f"{name} {d}, " + ", ".join(map(str, r)))

    def fadd(self, d, n, m): self._fp(0x1E202800, "fadd", d, n, m)
    def fsub(self, d, n, m): self._fp(0x1E203800, "fsub", d, n, m)
    def fmul(self, d, n, m): self._fp(0x1E200800, "fmul", d, n, m)
    def fdiv(self, d, n, m): self._fp(0x1E201800, "fdiv", d, n, m)
    def fmax(self, d, n, m): self._fp(0x1E204800, "fmax", d, n, m)
    def fmin(self, d, n, m): self._fp(0x1E205800, "fmin", d, n, m)
    def fmadd(self, d, n, m, a): self._fp(0x1F000000, "fmadd", d, n, m, a)
    def fmsub(self, d, n, m, a): self._fp(0x1F008000, "fmsub", d, n, m, a)
    def fsqrt(self, d, n): self._fp(0x1E21C000, "fsqrt", d, n)
    def fneg(self, d, n): self._fp(0x1E214000, "fneg", d, n)
    def fabs(self, d, n): self._fp(0x1E20C000, "fabs", d, n)

    def fcmp(self, n, m=None):
        dbl = (n.kind == "d") << 22
        self.emit(0x1E202000 | dbl | (m.n << 16 if m else 8) | n.n << 5, f"fcmp {n}, " + (str(m) if m else "#0.0"))

    def fcvt(self, d, n):
        self.emit((0x1E22C000 if d.kind == "d" else 0x1E624000) | n.n << 5 | d.n, f"fcvt {d}, {n}")

    def fmov(self, d, n):
        k = d.kind + n.kind
        word = dict(ss=0x1E204000, dd=0x1E604000, dx=0x9E670000, xd=0x9E660000, sw=0x1E270000, ws=0x1E260000)[k]
        self.emit(word | n.n << 5 | d.n, f"fmov {d}, {n}")

    def scvtf(self, d, n):
        self.emit(0x1E220000 | (n.kind == "x") << 31 | (d.kind == "d") << 22 | n.n << 5 | d.n, f"scvtf {d}, {n}")

    def fcvtzs(self, d, n):
        self.emit(0x1E380000 | (d.kind == "x") << 31 | (n.kind == "d") << 22 | n.n << 5 | d.n, f"fcvtzs {d}, {n}")

    # -- vectors of four floats ----------------------------------------------
    def fmul4(self, d, n, m, lane):
        self.emit(0x4F809000 | (lane & 1) << 21 | (lane >> 1) << 11 | m.n << 16 | n.n << 5 | d.n, f"fmul v{d.n}.4s, v{n.n}.4s, v{m.n}.s[{lane}]")

    def fmla4(self, d, n, m, lane):
        self.emit(0x4F801000 | (lane & 1) << 21 | (lane >> 1) << 11 | m.n << 16 | n.n << 5 | d.n, f"fmla v{d.n}.4s, v{n.n}.4s, v{m.n}.s[{lane}]")

    def fadd4(self, d, n, m):
        self.emit(0x4E20D400 | m.n << 16 | n.n << 5 | d.n, f"fadd v{d.n}.4s, v{n.n}.4s, v{m.n}.4s")

    def fsub4(self, d, n, m):
        self.emit(0x4EA0D400 | m.n << 16 | n.n << 5 | d.n, f"fsub v{d.n}.4s, v{n.n}.4s, v{m.n}.4s")

    # -- conveniences --------------------------------------------------------
    def push(self, *regs):
        """Frame record plus callee-saved pairs; pop with the same list."""
        regs = [fp, lr, *regs] + ([xzr] if len(regs) & 1 else [])
        size = 8 * len(regs)
        self.stp(fp, lr, sp, -size, "pre")
        self.mov(fp, sp)
        for k in range(2, len(regs), 2):
            self.stp(regs[k], regs[k + 1], sp, 8 * k)

    def pop(self, *regs):
        regs = [fp, lr, *regs] + ([xzr] if len(regs) & 1 else [])
        for k in range(2, len(regs), 2):
            self.ldp(regs[k], regs[k + 1], sp, 8 * k)
        self.ldp(fp, lr, sp, 8 * len(regs), "post")
        self.ret()


BASE, PAGE, FILE = 0x140000000, 0x1000, 0x200


def up(v, a):
    return -(-v // a) * a


def build(make, imports, cls=Asm, bss=0, stack=0x800000, console=True):
    """make(asm, iat) emits the program and returns its entry label.

    iat maps an import name to its RVA offset from the start of .text, which
    the code reaches with adr; the layout is found in two passes."""
    base = 1 << 16
    for _ in range(2):
        a = cls()
        names = {}
        idt = 20 * (len(imports) + 1)
        at = up(idt, 16)
        for dll, fns in imports.items():
            for n in fns:
                names[n] = base + at
                at += 8
            at += 8
        a.iat = names
        entry = make(a)
        code, size = a.finish()
        base = up(len(code), PAGE)
    data_rva = PAGE + base
    # Import directory: descriptors, address tables, lookup tables, names.
    strings = b""
    at = up(idt, 16)
    iat_at = at
    count = sum(len(f) + 1 for f in imports.values())
    look_at = iat_at + 8 * count
    text_at = look_at + 8 * count
    descriptors, thunks = b"", b""
    k = 0
    for dll, fns in imports.items():
        hints = []
        for n in fns:
            hints.append(data_rva + text_at + len(strings))
            strings += (b"\0\0" + n.encode() + b"\0").ljust(up(len(n) + 3, 2), b"\0")
        name = data_rva + text_at + len(strings)
        strings += (dll.encode() + b"\0").ljust(up(len(dll) + 1, 2), b"\0")
        descriptors += struct.pack("<IIIII", data_rva + look_at + 8 * k, 0, 0, name, data_rva + iat_at + 8 * k)
        thunks += struct.pack(f"<{len(hints) + 1}Q", *hints, 0)
        k += len(fns) + 1
    data = descriptors.ljust(iat_at, b"\0") + thunks + thunks + strings
    assert len(data) <= 0x1000
    data = data.ljust(0x1000, b"\0")
    raw_text, raw_data = up(len(code), FILE), up(len(data), FILE)
    total = data_rva + up(0x1000 + bss, PAGE)
    dos = b"MZ".ljust(60, b"\0") + struct.pack("<I", 0x80)
    dos = dos.ljust(0x80, b"\0")
    head = b"PE\0\0" + struct.pack("<HHIIIHH", 0xAA64, 2, 0, 0, 0, 240, 0x22)
    opt = struct.pack("<HBBIIIII", 0x20B, 14, 0, raw_text, raw_data, bss, PAGE + entry.at, PAGE)
    opt += struct.pack("<QIIHHHHHHIIIIHH", BASE, PAGE, FILE, 6, 2, 0, 0, 6, 2, 0, total, 0x400, 0, 3 if console else 2, 0x8160)
    opt += struct.pack("<QQQQII", stack, 0x10000, 0x100000, 0x1000, 0, 16)
    dirs = [(0, 0)] * 16
    dirs[1] = (data_rva, idt)
    dirs[12] = (data_rva + iat_at, 8 * count)
    opt += b"".join(struct.pack("<II", *d) for d in dirs)
    sections = b".text\0\0\0" + struct.pack("<IIIIIIHHI", len(code), PAGE, raw_text, 0x400, 0, 0, 0, 0, 0x60000020)
    sections += b".data\0\0\0" + struct.pack("<IIIIIIHHI", 0x1000 + bss, data_rva, raw_data, 0x400 + raw_text, 0, 0, 0, 0, 0xC0000040)
    exe = (dos + head + opt + sections).ljust(0x400, b"\0") + code.ljust(raw_text, b"\0") + data.ljust(raw_data, b"\0")
    return exe, a, size


def hex_source(exe, a, size, title):
    """The image as commented hex: one instruction per line, sixteen data bytes per line."""
    out = [f"# {line}" for line in title]
    row = lambda b: " ".join(f"{x:02x}" for x in b)

    def rows(lo, hi):
        for k in range(lo, hi, 16):
            out.append(row(exe[k:min(k + 16, hi)]))

    out.append("# -- headers")
    rows(0, 0x400)
    names = {}
    for l, b, _ in a.pool:
        names.setdefault(l.at, l.name)
    for k in range(0, size, 4):
        for n in a.marks.get(k, []):
            out.append(f"# {n}:  ({PAGE + k:#x})")
        out.append(f"{row(exe[0x400 + k:0x404 + k])}  # {a.text[k // 4]}")
    out.append("# -- constants and imports")
    rows(0x400 + size, len(exe))
    return "\n".join(out) + "\n"


def from_hex(text):
    """The inverse: strip comments, concatenate bytes."""
    return bytes.fromhex(" ".join(line.split("#")[0] for line in text.splitlines()))

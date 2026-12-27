"""The shoothouse host as ARM64 machine code: writes range.hex and range.exe.

    python host/range.py

    range.exe                           play the tour in a window
    range.exe fast                      the same without waiting for the display
    range.exe bench <warmup> <frames>   render offscreen as fast as possible
    range.exe dump <frames>             save the output of the captured frames

In the window: hold the left button to look, WASD and QE to fly, Shift to fly
faster, Space to stop time, T to return to the tour, Escape to leave.

The program maps range.pak, walks its boot script (driver calls), then renders
the tour: every frame it copies the CPU state into memory shared with the GPU,
decides which passes run, patches their prebuilt call records and fires them.
Register use inside a frame: x19 frames rendered so far, x20 tour record, x21 bank of
call records for this parity, x22 pass flags, x23 packet, x27 first driver
error, x28 base of the hot memory. x18 belongs to Windows and is never used.
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from a64 import *

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "build", os.environ.get("RANGE_BUILD", "host"))
L = json.load(open(os.path.join(OUT, "layout.json")))
BASE, HOT = L["base"], 1 << 24
AT, PK, PT, NAMES = L["at"], L["packet"], L["parts"], L["names"]
IMAGE, SCRATCH = 8 << 20, HOT - 4096      # offsets of the read-back image and a path buffer
LOCALS = 48                                # outgoing stack arguments live below this
GENERIC_READ, GENERIC_WRITE = 0x80000000, 0x40000000
IMPORTS = {"KERNEL32.dll": ["VirtualAlloc", "GetModuleFileNameA", "CreateFileA", "ReadFile", "WriteFile", "CreateFileMappingA",
                            "MapViewOfFileEx", "LoadLibraryExA", "GetProcAddress", "GetCommandLineA", "GetStdHandle", "ExitProcess",
                            "QueryPerformanceCounter", "QueryPerformanceFrequency", "CloseHandle"]}
# Offsets in the hot block "view": the free camera and the window's state.
YAW, PITCH, EYE, FREE, PAUSED, QUIT, MOUSE, DRAG, SEEN = 0, 8, 16, 32, 36, 40, 48, 56, 64
x, w_ = X, W
FRAME, REC, BANK, FLAGS, PACKET = X[19], X[20], X[21], X[22], X[23]
STATUS, HOTBASE = X[27], X[28]


class Host(Asm):
    def os(self, name, *args):
        """Call an imported function with constant or register arguments."""
        self.arguments(*args)
        l = Label(name)
        l.at = self.iat[name]
        self.adr(X[16], l)
        self.ldr(X[16], X[16])
        self.blr(X[16])

    def driver(self, name, *args):
        self.arguments(*args)
        self.near(X[16], NAMES[name])
        self.ldr(X[16], X[16])
        self.blr(X[16])

    def arguments(self, *args):
        for k, v in enumerate(args):
            r = X[k] if k < 8 else X[9]
            if isinstance(v, Label):
                self.adr(r, v)
            elif isinstance(v, tuple):  # address relative to a register
                self.add(r, v[0], v[1])
            elif not (isinstance(v, Reg) and v.n == r.n and v.name != "sp"):
                self.mov(r, v)
            if k >= 8:
                self.str(r, sp, 8 * (k - 8))

    def near(self, r, address):
        """Address inside the hot memory."""
        self.add(r, HOTBASE, address - BASE)

    def bank(self, r, name, extra=0):
        self.add(r, BANK, AT[name] + extra)

    def fire(self, name, check=True):
        """Run a prebuilt call of this frame's bank."""
        self.bank(X[0], name)
        self.bl(self.kick)
        if check:
            self.orr(W[27], W[27], W[0])

    def copy(self, dst, src, size):
        """Move size bytes; x0 and x1 end just past them."""
        self.add(X[0], *dst) if isinstance(dst, tuple) else self.mov(X[0], dst)
        if src is not None:
            self.add(X[1], *src) if isinstance(src, tuple) else self.mov(X[1], src)
        self.mov(X[2], size) if not isinstance(size, Reg) else self.mov(X[2], size)
        self.bl(self.mover)

    def say(self, text):
        self.adr(X[0], self.data(text, "text", 1))
        self.bl(self.print_text)


def subroutines(a):
    """Leaves shared by everything else."""
    # kick(record): load fourteen arguments and jump; the caller owns the stack slots.
    a.put(a.kick)
    a.ldp(Q[0], Q[1], X[0], 80)
    a.ldr(Q[2], X[0], 112)
    a.stp(Q[0], Q[1], sp)
    a.str(Q[2], sp, 32)
    a.ldr(X[16], X[0])
    a.ldp(X[2], X[3], X[0], 32)
    a.ldp(X[4], X[5], X[0], 48)
    a.ldp(X[6], X[7], X[0], 64)
    a.ldp(X[0], X[1], X[0], 16)
    a.br(X[16])
    # mover(dst, src, bytes): streaming store pairs, sizes are multiples of 16.
    a.put(a.mover)
    loop, odd, end = a.label("move64"), a.label("move16"), a.label("moved")
    a.subs(X[2], X[2], 64)
    a.b(odd, "lo")
    a.put(loop)
    a.ldp(Q[0], Q[1], X[1])
    a.ldp(Q[2], Q[3], X[1], 32)
    a.add(X[1], X[1], 64)
    a.stp(Q[0], Q[1], X[0], 0, "nt")
    a.stp(Q[2], Q[3], X[0], 32, "nt")
    a.add(X[0], X[0], 64)
    a.subs(X[2], X[2], 64)
    a.b(loop, "hs")
    a.put(odd)
    a._addsub("adds", X[2], X[2], 64, 0, 1)
    a.b(end, "eq")
    tail = a.put("move_tail")
    a.ldr(Q[0], X[1], 16, mode="post")
    a.str(Q[0], X[0], 16, mode="post")
    a.subs(X[2], X[2], 16)
    a.b(tail, "ne")
    a.put(end)
    a.ret()
    # print_text(zero-terminated)
    a.put(a.print_text)
    a.push(X[19], X[20])
    a.sub(sp, sp, 64)
    a.mov(X[19], X[0])
    a.mov(X[20], 0)
    n = a.put("length")
    a.ldrb(W[9], X[19], index=X[20])
    a.add(X[20], X[20], 1)
    a.cbnz(W[9], n)
    a.os("GetStdHandle", -11 & 0xffffffff)
    a.sub(X[20], X[20], 1)
    a.str(xzr, sp, 0)
    a.os("WriteFile", X[0], X[19], X[20], (sp, 48), 0)
    a.add(sp, sp, 64)
    a.pop(X[19], X[20])
    # print_number(value, decimals)
    a.put(a.print_number)
    a.push(X[19])
    a.sub(sp, sp, 48)
    a.add(X[9], sp, 40)
    a.strb(wzr, X[9])
    a.mov(X[10], 10)
    a.mov(X[13], 46)
    digit, plain = a.put("digit"), a.label("plain")
    a.udiv(X[11], X[0], X[10])
    a.msub(X[12], X[11], X[10], X[0])
    a.add(X[12], X[12], 48)
    a.strb(W[12], X[9], -1, mode="pre")
    a.sub(X[1], X[1], 1)
    a.cbnz(X[1], plain)
    a.strb(W[13], X[9], -1, mode="pre")
    a.put(plain)
    a.mov(X[0], X[11])
    a.cbnz(X[0], digit)
    a.tbz(X[1], 63, digit)  # still inside the decimals, or the zero before them
    a.mov(X[0], X[9])
    a.bl(a.print_text)
    a.add(sp, sp, 48)
    a.pop(X[19])


def boot_script(a):
    """run_script(first word): driver calls, value moves and address fixes."""
    ip, word, box = X[19], X[9], 64
    a.put(a.run_script)
    a.push(X[19])
    a.sub(sp, sp, box + 112)
    a.mov(ip, X[0])
    top = a.put("step")
    call, copy32, fix, done, bad = (a.label(n) for n in ("call", "copy32", "fix", "script_done", "script_failed"))
    a.ldr(word, ip)
    a.and_(W[10], W[9], 0xff)
    a.cbz(W[10], done)
    a.cmp(W[10], 2)
    a.b(call, "lo")
    a.cmp(W[10], 3)
    a.b(copy32, "eq")
    load, span, copy64 = a.label("load"), a.label("span"), a.label("copy64")
    a.b(copy64, "lo")
    a.cmp(W[10], 5)
    a.b(fix, "lo")
    a.b(load, "eq")
    a.b(span, "hi")
    for wide in (1, 0):
        a.put(copy64 if wide else copy32)
        r = X if wide else W
        a.ldp(X[11], X[12], ip, 8)
        a.ldr(X[13], ip, 24)
        a.ldr(r[14], X[12])
        a.add(r[14], r[14], r[13])
        a.str(r[14], X[11])
        a.add(ip, ip, 32)
        a.b(top)
    for l in (load, span):
        a.put(l)
        a.ldp(X[11], X[12], ip, 8)
        a.ldr(X[13], ip, 24)
        if l is load:  # through a pointer
            a.ldr(X[12], X[12])
            a.ldr(X[14], X[12], index=X[13])
        else:  # difference of two integers
            a.ldr(W[12], X[12])
            a.ldr(W[13], X[13])
            a.sub(W[14], W[13], W[12])
        a.str(X[14], X[11])
        a.add(ip, ip, 32)
        a.b(top)
    a.put(fix)
    a.ldr(X[14], ip, 8)
    a.ldr(X[14], X[14])
    a.ubfx(X[10], word, 8, 32)
    a.add(ip, ip, 16)
    each = a.put("fix_one")
    a.ldr(X[11], ip, 8, mode="post")
    a.ldr(X[12], X[11])
    a.add(X[12], X[12], X[14])
    a.str(X[12], X[11])
    a.subs(X[10], X[10], 1)
    a.b(each, "ne")
    a.b(top)
    a.put(call)
    a.ubfx(X[10], word, 8, 8)
    a.lsr(X[11], word, 32)
    a.add(X[12], ip, 24)
    a.add(X[13], sp, box)
    ready, value = a.label("ready"), a.label("value")
    a.cbz(X[10], ready)
    arg = a.put("argument")
    a.ldr(X[14], X[12], 8, mode="post")
    a.tbz(X[11], 0, value)
    a.ldr(X[14], X[14])
    a.put(value)
    a.lsr(X[11], X[11], 1)
    a.str(X[14], X[13], 8, mode="post")
    a.subs(X[10], X[10], 1)
    a.b(arg, "ne")
    a.put(ready)
    a.ldp(Q[0], Q[1], sp, box + 64)
    a.ldr(Q[2], sp, box + 96)
    a.stp(Q[0], Q[1], sp)
    a.str(Q[2], sp, 32)
    a.ldr(X[16], ip, 8)
    a.ldr(X[16], X[16])
    direct = a.label("direct")
    a.tbz(word, 24, direct)
    a.lsr(X[14], word, 48)  # a method: object -> table -> entry
    a.ldr(X[16], X[16])
    a.ldr(X[16], X[16], index=X[14], scaled=True)
    a.put(direct)
    for k in range(6, -2, -2):
        a.ldp(X[k], X[k + 1], sp, box + 8 * k)
    a.blr(X[16])
    a.ldr(word, ip)
    a.ldr(X[11], ip, 16)
    nostore = a.label("no_result")
    a.cbz(X[11], nostore)
    a.str(X[0], X[11])
    a.put(nostore)
    a.ubfx(X[12], word, 16, 2)
    good, zero, nonzero = a.label("good"), a.label("zero"), a.label("nonzero")
    a.cbz(X[12], zero)
    a.cmp(X[12], 2)
    a.b(good, "eq")
    a.b(nonzero, "lo")
    a.tbz(W[0], 31, good)
    a.b(bad)
    a.put(nonzero)
    a.cbnz(X[0], good)
    a.b(bad)
    a.put(zero)
    a.cbnz(W[0], bad)
    a.put(good)
    a.ubfx(X[10], word, 8, 8)
    a.add(ip, ip, X[10], 3)
    a.add(ip, ip, 24)
    a.b(top)
    a.put(bad)
    a.mov(X[20], X[0])
    a.say("boot step ")
    a.mov(X[0], ip)
    a.mov(X[1], 0)
    a.bl(a.print_number)
    a.say(" failed with ")
    a.and_(X[0], X[20], 0xffffffff)
    a.mov(X[1], 0)
    a.bl(a.print_number)
    a.say("\r\n")
    a.os("ExitProcess", 1)
    a.put(done)
    a.add(sp, sp, box + 112)
    a.pop(X[19])


def frame(a):
    """render(tour frame, frames so far): one frame, submitted but not awaited."""
    keep = [X[k] for k in range(19, 25)]
    u = lambda k: PT["uniform"] + 4 * k
    a.put(a.render)
    a.push(*keep)
    a.sub(sp, sp, LOCALS + 32)
    a.mov(FRAME, X[1])
    # Tour record, bank and shared packet of this frame.
    a.near(REC, L["records"])
    a.add(X[9], X[0], X[0], 1)
    a.add(REC, REC, X[9], 4)
    a.mov(BANK, L["bank"])
    a.mov(X[9], L["bank_stride"])
    a.and_(X[10], FRAME, 1)
    a.madd(BANK, X[10], X[9], BANK)
    a.bank(X[9], "packet")
    a.ldr(PACKET, X[9])
    a.ldr(FLAGS, REC, 24)
    # The packet is free once the frame that used it last has finished.
    fresh = a.label("fresh")
    a.cmp(FRAME, 2)
    a.b(fresh, "lo")
    a.fire("wait")
    a.fire("time")
    a.bank(X[9], "elapsed")
    a.ldr(W[10], X[9])
    a.sub(X[11], FRAME, 2)
    time_slot(a, X[11], X[11])
    a.str(W[10], X[11], 8)
    a.put(fresh)
    time_slot(a, X[9], FRAME)
    a.os("QueryPerformanceCounter", X[9])
    # CPU state goes straight from the mapped tour into the packet.
    src, live = X[24], X[23 + 2]
    a.str(X[25], sp, LOCALS + 16)
    a.ldr(src, REC)
    a.near(live, NAMES["live"])
    a.copy(live, src, L["frame"])
    a.str(W[FRAME.n], live, u(84))
    a.near(X[9], NAMES["view"])
    a.ldr(W[10], X[9], QUIT + 4)
    a.cbz(W[10], a.fixed_view)
    a.mov(X[0], live)
    a.bl(a.aim)
    a.put(a.fixed_view)
    a.copy(PACKET, live, L["frame"])
    a.copy((PACKET, PK["objects"]), (src, PT["objects"]), 9040)
    a.copy((PACKET, PK["bounds"]), None, 7104)
    a.ldr(X[1], REC, 8)
    a.near(X[9], NAMES["view"])  # nothing moves while time is stopped
    a.ldr(W[9], X[9], PAUSED)
    a.add(X[10], src, PT["objects"])
    a.cmp(W[9], 0)
    a.csel(X[1], X[1], X[10], "eq")
    a.copy((PACKET, PK["last"]), None, 9040)
    a.add(X[1], src, PT["swept"])
    end = X[9]
    skip, sized = a.label("no_swept"), a.label("no_effects")
    a.mov(X[10], PK["swept"])
    a.ldp(W[3], W[4], REC, 16)
    a.cbz(X[3], skip)
    a.add(X[10], X[10], X[3])
    a.copy((PACKET, PK["swept"]), None, X[3])
    a.put(skip)
    a.cbz(X[4], sized)
    a.mov(X[10], PK["effects"])
    a.add(X[0], PACKET, X[10])
    a.add(X[10], X[10], X[4])
    a.mov(X[2], X[4])
    a.bl(a.mover)
    a.put(sized)
    a.bank(X[9], "send", 16 + 16)
    a.str(X[10], X[9])
    a.dmb()
    a.fire("begin")
    a.fire("send")
    # The frame uniform travels inside each kernel's parameter block.
    for name in L["uniforms"]:
        if not name.startswith(("cloth", "publish")):
            a.add(X[0], BANK, AT[name])
            a.mov(X[1], live)
            a.mov(X[2], L["frame"])
            a.bl(a.mover)
    cloth(a, src)
    # Pose, then refit what moved; the scene is rebuilt now and then.
    for k in ("skin", "refitWeapon", "refitCloth", "instances"):
        a.fire(k)
    refit, built = a.label("refit"), a.label("built")
    a.near(X[9], NAMES["ias"])
    a.ldr(X[9], X[9])
    a.str(X[9], sp, LOCALS)
    a.tst(FRAME, L["rebuild"] - 1)
    a.b(refit, "ne")
    a.fire("buildScene")
    a.b(built)
    a.put(refit)
    a.fire("refitScene")
    a.put(built)
    a.near(X[9], NAMES["ias"])
    a.ldr(X[9], X[9])
    a.ldr(X[10], sp, LOCALS)
    a.cmp(X[9], X[10])  # the packet already holds this handle
    a.cset(W[9], "ne")
    a.orr(W[27], W[27], W[9])
    light_transport(a, live, u)
    picture(a)
    a.fire("end")
    a.fire("flush", check=False)
    a.os("QueryPerformanceCounter", (sp, LOCALS))
    time_slot(a, X[9], FRAME)
    a.ldr(X[25], sp, LOCALS + 16)
    a.ldr(X[10], sp, LOCALS)
    a.ldr(X[11], X[9])
    a.sub(X[10], X[10], X[11])
    a.str(W[10], X[9], 12)
    a.cbnz(W[27], a.failed)
    a.add(sp, sp, LOCALS + 32)
    a.pop(*keep)


def time_slot(a, r, index):
    """Address of a frame's timing record; the last 4096 are kept."""
    t = X[12]
    a.and_(t, index, 4095)
    a.near(r, L["times"])
    a.add(r, r, t, 4)


def cloth(a, src):
    """Zero to two solver steps; each has its own uniform, publishing takes the next."""
    step, blocks = X[25], X[26]
    a.stp(step, blocks, sp, LOCALS)
    a.ldr(W[25], REC, 28)
    a.near(X[9], NAMES["view"])
    a.ldr(W[9], X[9], PAUSED)
    a.cmp(W[9], 0)
    a.csel(X[25], X[25], xzr, "eq")
    a.add(blocks, src, PT["cloth"])
    publish = a.label("publish")
    a.cbz(step, publish)
    top = a.put("cloth_step")
    for k in range(7):
        a.add(X[0], BANK, AT[f"cloth{k}.uniform"])
        a.mov(X[1], blocks)
        a.mov(X[2], L["cloth"])
        a.bl(a.mover)
        a.fire(f"cloth{k}")
    a.add(blocks, blocks, L["cloth"])
    a.subs(step, step, 1)
    a.b(top, "ne")
    a.put(publish)
    a.add(X[0], BANK, AT["publish.uniform"])
    a.mov(X[1], blocks)
    a.mov(X[2], L["cloth"])
    a.bl(a.mover)
    a.fire("publish")
    a.ldp(step, blocks, sp, LOCALS)


def light_transport(a, src, u):
    """Shadow maps, the budgeted gather, exchange and moving bounce light."""
    def when(bit, body):
        off = a.label("skip")
        a.tbz(W[FLAGS.n], bit, off)
        body()
        a.put(off)

    def field(name, k, reg):
        a.bank(X[9], name, 16 + 8 * k)
        a.str(reg, X[9])

    when(0, lambda: a.fire("beamDepth"))
    assert L["blocks"]["seedReturns"][1] == L["blocks"]["impulseDepth"][2] == 1
    a.ldr(W[10], REC, 32)
    a.mov(X[11], L["blocks"]["gather"][0])
    a.mul(X[11], X[10], X[11])
    field("gather", 5, X[11])
    a.fire("gather")
    # A lighting change goes through every vertex for three frames; otherwise
    # only the vertices that were just gathered exchange light.
    settle = X[12]
    a.near(X[13], NAMES["settle"])
    a.ldr(W[12], X[13])
    a.ldr(W[10], REC, 32)
    a.ldr(W[9], src, u(149))
    a.ldr(W[11], src, u(151))
    a.orr(W[9], W[9], W[11])
    a.lsl(W[9], W[9], 1)  # minus zero counts as zero
    reset, kept, some, exchanged = (a.label(n) for n in ("restart", "kept", "some", "exchanged"))
    a.cbnz(W[9], reset)
    a.cmp(FRAME, 4)
    a.b(reset, "lo")
    a.cmp(W[10], 1000)
    a.b(kept, "ls")
    a.put(reset)
    a.mov(W[12], 3)
    a.put(kept)
    a.cmp(W[12], 0)
    a.cset(W[14], "ne")
    a.bank(X[9], "vertexStage.everyone_n")
    a.str(W[14], X[9])
    a.sub(W[12], W[12], W[14])
    a.str(W[12], X[13])
    a.cbz(W[14], some)
    a.fire("exchange")
    a.b(exchanged)
    a.put(some)
    field("exchangeSome", 1, X[10])
    a.fire("exchangeSome")
    a.put(exchanged)
    when(1, lambda: a.fire("gunMap"))
    calm = a.label("no_pulse")
    a.ldr(W[10], REC, 40)
    a.cbz(W[10], calm)
    field("impulseDepth", 7, X[10])
    a.fire("impulseDepth")
    a.put(calm)

    def returns():
        a.ldr(W[10], REC, 44)
        field("seedReturns", 6, X[10])
        a.fire("seedReturns")
        a.fire("spreadReturns")
    when(2, returns)
    a.fire("vertexStage")


def picture(a):
    for k in ("sightCoarse", "sightFine", "surface", "rays"):
        a.fire(k)
    none = a.label("no_effect")
    a.ldr(W[10], REC, 36)
    a.bank(X[9], "light.quads_n")
    a.str(W[10], X[9])
    a.cbz(W[10], none)
    a.bank(X[9], "effectSetup", 16 + 40)
    a.str(X[10], X[9])
    a.fire("effectSetup")
    a.put(none)
    for k in ("light", "glare", "halo", "resolveTile", "shutter"):
        a.fire(k)


def start(a):
    """Entry: memory, pak, boot script, then the chosen mode."""
    entry = a.put("start")
    a.mov(X[28], BASE)
    a.mov(STATUS, 0)
    a.sub(sp, sp, 128)
    a.os("VirtualAlloc", HOTBASE, HOT, 0x3000, 4)
    a.cbz(X[0], a.no_pak)
    path = X[21]
    a.add(path, HOTBASE, SCRATCH)
    a.os("GetModuleFileNameA", 0, path, 512)
    a.add(X[9], path, X[0])
    a.mov(W[10], int.from_bytes(b"pa", "little"))
    a.strh(W[10], X[9], -3)
    a.mov(W[10], ord("k"))
    a.strb(W[10], X[9], -1)
    a.str(xzr, sp, 0)
    a.os("CreateFileA", path, GENERIC_READ, 1, 0, 3, 0x80, 0)
    a.mov(X[19], X[0])
    a._addsub("cmn", wzr, X[0], 1, 0, 1)
    a.b(a.no_pak, "eq")
    a.str(xzr, sp, 0)
    a.os("ReadFile", X[19], HOTBASE, L["hot"], (sp, 64), 0)
    a.ldr(X[9], HOTBASE)
    a.mov(X[10], L["stamp"])
    a.cmp(X[9], X[10])
    a.b(a.no_pak, "ne")
    a.os("CreateFileMappingA", X[19], 0, 2, 0, 0, 0)
    a.cbz(X[0], a.no_pak)
    a.os("MapViewOfFileEx", X[0], 4, 0, HOT, 0, BASE + HOT)
    a.cbz(X[0], a.no_pak)
    for n in ("LoadLibraryExA", "GetProcAddress"):
        l = Label(n)
        l.at = a.iat[n]
        a.adr(X[9], l)
        a.ldr(X[9], X[9])
        a.near(X[10], NAMES[n])
        a.str(X[9], X[10])
    a.os("QueryPerformanceFrequency", (HOTBASE, SCRATCH))
    a.ldr(X[26], HOTBASE, SCRATCH) if SCRATCH < 32760 else (a.add(X[9], HOTBASE, SCRATCH), a.ldr(X[26], X[9]))
    a.os("QueryPerformanceCounter", (sp, 72))
    a.mov(X[0], L["boot"])
    a.bl(a.run_script)
    a.os("QueryPerformanceCounter", (sp, 80))
    a.say("boot ")
    a.ldp(X[9], X[10], sp, 72)
    a.sub(X[0], X[10], X[9])
    a.bl(a.print_ms)
    a.say(" ms\r\n")
    # Command line: skip the program name, then a word and up to two numbers.
    a.os("GetCommandLineA")
    word, quote = a.label("name"), a.label("quoted")
    after = a.label("after_name")
    a.ldrb(W[9], X[0], 1, mode="post")
    a.cmp(W[9], 34)
    a.b(quote, "eq")
    a.put(word)
    a.ldrb(W[9], X[0], 1, mode="post")
    a.cbz(W[9], a.window)
    a.cmp(W[9], 32)
    a.b(word, "ne")
    a.b(after)
    a.put(quote)
    a.ldrb(W[9], X[0], 1, mode="post")
    a.cbz(W[9], a.usage)
    a.cmp(W[9], 34)
    a.b(quote, "ne")
    a.put(after)
    a.ldrb(W[25], X[0], 1, mode="post")
    a.cmp(W[25], 32)
    a.b(after, "eq")
    a.cbz(W[25], a.window)
    for r in (X[23], X[24]):
        a.bl(a.parse)
        a.mov(r, X[1])
    a.cmp(W[25], ord("d"))
    a.b(a.dump, "eq")
    a.cmp(W[25], ord("f"))
    a.b(a.window, "eq")
    a.cmp(W[25], ord("b"))
    a.b(a.usage, "ne")
    bench(a)
    dump(a)
    window(a)
    a.put(a.usage)
    a.say("range.exe [fast | bench <warmup> <frames> | dump <frames>]\r\n")
    a.os("ExitProcess", 2)
    a.put(a.no_pak)
    a.say("range.pak is missing or belongs to another build\r\n")
    a.os("ExitProcess", 3)
    a.put(a.failed)
    a.say("driver error ")
    a.mov(X[0], STATUS)
    a.mov(X[1], 0)
    a.bl(a.print_number)
    a.say(" in frame ")
    a.mov(X[0], FRAME)
    a.mov(X[1], 0)
    a.bl(a.print_number)
    a.say("\r\n")
    a.os("ExitProcess", 4)
    # parse(text) -> x0 behind it, x1 the next number (0 if none)
    a.put(a.parse)
    a.mov(X[1], 0)
    a.mov(X[11], 10)
    seek, digits, stop = a.put("seek"), a.label("digits"), a.label("stop")
    a.ldrb(W[9], X[0])
    a.cbz(W[9], stop)
    a.sub(W[10], W[9], 48)
    a.cmp(W[10], 9)
    a.b(digits, "ls")
    a.add(X[0], X[0], 1)
    a.b(seek)
    a.put(digits)
    a.madd(X[1], X[1], X[11], X[10])
    a.ldrb(W[9], X[0], 1, mode="pre")
    a.sub(W[10], W[9], 48)
    a.cmp(W[10], 9)
    a.b(digits, "ls")
    a.put(stop)
    a.ret()
    # print_ms(ticks): milliseconds with three decimals; x26 ticks per second
    a.put(a.print_ms)
    a.mov(X[9], 1000000)
    a.mul(X[0], X[0], X[9])
    a.udiv(X[0], X[0], X[26])
    a.mov(X[1], 3)
    a.b(a.print_number)
    return entry


def save(a, name, address, size):
    """Write a block of memory to a file in the working directory."""
    a.os("CreateFileA", a.data(name, "file", 1), GENERIC_WRITE, 0, 0, 2, 0x80, 0)
    a.mov(X[20], X[0])
    a.str(xzr, sp, 0)
    a.os("WriteFile", X[20], address, size, (sp, 64), 0)
    a.os("CloseHandle", X[20])


def bench(a):
    """x23 warmup frames, x24 measured frames."""
    total, k = X[22], X[21]
    a.mov(X[9], L["count"])
    a.add(total, X[23], X[24])
    a.cmp(total, X[9])
    a.csel(total, total, X[9], "lo")
    a.mov(k, 0)
    top = a.put("bench_frame")
    a.mov(X[0], k)
    a.mov(X[1], k)
    a.bl(a.render)
    a.add(k, k, 1)
    a.cmp(k, total)
    a.b(top, "lo")
    a.driver("cuCtxSynchronize")
    # Mean time between frame starts over the measured frames.
    a.near(X[19], L["times"])
    a.sub(X[25], total, X[23])
    a.sub(X[25], X[25], 1)
    a.add(X[9], X[19], X[23], 4)
    a.add(X[10], X[19], total, 4)
    a.ldr(X[9], X[9])
    a.ldr(X[10], X[10], -16)
    a.sub(X[20], X[10], X[9])
    a.say("frame ")
    a.udiv(X[0], X[20], X[25])
    a.bl(a.print_ms)
    a.say(" ms, ")
    a.mul(X[9], X[25], X[26])
    a.mov(X[10], 100)
    a.mul(X[9], X[9], X[10])
    a.udiv(X[0], X[9], X[20])
    a.mov(X[1], 2)
    a.bl(a.print_number)
    a.say(" frames per second\r\n")
    a.mov(X[2], total)
    a.lsl(X[24], total, 4)
    save(a, "range.times", X[19], X[24])
    a.os("ExitProcess", 0)


def dump(a):
    """Append the output image of every captured frame to range.frames."""
    a.put(a.dump)
    k, file, size = X[21], X[22], L["width"] * L["height"] * 4
    a.os("CreateFileA", a.data("range.frames", "file", 1), GENERIC_WRITE, 0, 0, 2, 0x80, 0)
    a.mov(file, X[0])
    a.mov(k, 0)
    top, skip = a.put("dump_frame"), a.label("not_captured")
    a.mov(X[0], k)
    a.mov(X[1], k)
    a.bl(a.render)
    a.near(X[9], L["records"])
    a.add(X[10], k, k, 1)
    a.add(X[9], X[9], X[10], 4)
    a.ldr(W[9], X[9], 24)
    a.tbz(W[9], 3, skip)
    a.driver("cuCtxSynchronize")
    slot, offset = L["output"]
    a.near(X[9], slot)
    a.ldr(X[1], X[9])
    a.mov(X[10], offset)
    a.add(X[1], X[1], X[10])
    a.driver("cuMemcpyDtoH_v2", (HOTBASE, IMAGE), X[1], size)
    a.cbnz(W[0], a.failed)
    a.str(xzr, sp, 0)
    a.os("WriteFile", file, (HOTBASE, IMAGE), size, (sp, 64), 0)
    a.put(skip)
    a.add(k, k, 1)
    a.cmp(k, X[23])
    a.b(top, "lo")
    a.os("ExitProcess", 0)


def camera(a):
    """aim(live uniform): follow the recorded camera, or replace it by the free one."""
    live, v = X[0], X[9]
    F = lambda word: 4 * word          # offset of a float in the uniform
    CAM, LENS, WEAPON, LASTVP, LASTLENS, LASTWEAPON, LASTANIM, EYEF, ANIM = 16, 32, 48, 88, 112, 128, 144, 64, 72
    a.put(a.aim)
    a.near(v, NAMES["view"])
    a.ldr(W[10], v, FREE)
    free, seen, running = a.label("free_camera"), a.label("remember"), a.label("running")
    a.cbnz(W[10], free)
    # Tour: keep the free camera on the recorded one, so it can take over.
    for word, at in ((CAM + 2, YAW), (CAM + 0, YAW + 4), (CAM + 9, PITCH), (CAM + 5, PITCH + 4)):
        a.ldr(S[0], live, F(word))
        a.str(S[0], v, at)
    a.ldr(Q[0], live, F(EYEF))
    a.str(Q[0], v, EYE)
    a.b(seen)
    a.put(free)
    sy, cy, sn, cp = S[0], S[1], S[2], S[3]
    a.ldp(sy, cy, v, YAW)
    a.ldp(sn, cp, v, PITCH)
    zero = S[31]
    a.fmov(zero, wzr)
    right, upward, forward = (cy, zero, sy), (S[4], cp, S[5]), (S[6], sn, S[7])
    a.fmul(S[4], sy, sn)
    a.fmul(S[5], cy, sn)
    a.fneg(S[5], S[5])
    a.fmul(S[6], sy, cp)
    a.fneg(S[6], S[6])
    a.fmul(S[7], cy, cp)
    e = (S[16], S[17], S[18])
    a.ldp(e[0], e[1], v, EYE)
    a.ldr(e[2], v, EYE + 8)
    for col, basis in enumerate((right, upward, forward, e)):
        for row in range(3):
            a.str(basis[row], live, F(CAM + 4 * col + row))
    for row in range(3):
        a.str(e[row], live, F(EYEF + row))
    lens = (S[20], S[21], S[22], S[23])
    for r, word in zip(lens, (LENS, LENS + 5, LENS + 10, LENS + 14)):
        a.ldr(r, live, F(word))
    # Clip rows: right, up and forward scaled by the lens; the last is distance.
    for row, basis in enumerate((right, upward, forward)):
        for col in range(3):
            a.fmul(S[24], lens[row], basis[col])
            a.str(S[24], live, F(4 * col + row))
            if row == 2:
                a.str(basis[col], live, F(4 * col + 3))
        a.fmul(S[25], basis[0], e[0])
        a.fmadd(S[25], basis[1], e[1], S[25])
        a.fmadd(S[25], basis[2], e[2], S[25])
        a.fneg(S[25], S[25])
        a.fmul(S[24], lens[row], S[25])
        if row == 2:
            a.str(S[25], live, F(15))
            a.fadd(S[24], S[24], lens[3])
        a.str(S[24], live, F(12 + row))
    # The recorded hands stay with the recorded player: move them out of sight.
    a.mov(W[10], 0xC2480000)
    a.str(W[10], live, F(WEAPON + 13))
    a.str(W[10], live, F(LASTWEAPON + 13))
    a.put(seen)
    # Last frame's view is the one that was really shown.
    a.ldp(Q[0], Q[1], v, SEEN)
    a.ldp(Q[2], Q[3], v, SEEN + 32)
    a.ldp(Q[4], Q[5], live)
    a.ldp(Q[6], Q[7], live, 32)
    a.stp(Q[4], Q[5], v, SEEN)
    a.stp(Q[6], Q[7], v, SEEN + 32)
    first = a.label("first_view")
    a.ldr(W[10], v, SEEN + 128)
    a.mov(W[11], 1)
    a.str(W[11], v, SEEN + 128)
    a.cbz(W[10], first)
    a.stp(Q[0], Q[1], live, F(LASTVP))
    a.stp(Q[2], Q[3], live, F(LASTVP) + 32)
    a.put(first)
    a.ldr(W[10], v, PAUSED)
    a.cbz(W[10], running)
    for src, dst in ((LENS, LASTLENS), (WEAPON, LASTWEAPON)):
        a.add(X[10], live, F(dst))
        a.ldp(Q[0], Q[1], live, F(src))
        a.ldp(Q[2], Q[3], live, F(src) + 32)
        a.stp(Q[0], Q[1], X[10])
        a.stp(Q[2], Q[3], X[10], 32)
    a.ldr(Q[0], live, F(ANIM))
    a.str(Q[0], live, F(LASTANIM))
    for word in (148, 149, 151):  # and no lighting change is news twice
        a.str(wzr, live, F(word))
    a.put(running)
    a.ret()


def controls(a):
    # key(virtual key) -> flags "ne" while it is held
    a.put(a.key)
    a.push()
    a.near(X[16], NAMES["GetAsyncKeyState"])
    a.ldr(X[16], X[16])
    a.blr(X[16])
    a.tst(W[0], 0x8000)
    a.pop()
    # turn(x0: a sine and cosine, s0: small angle): add the angle
    a.put(a.turn)
    a.ldp(S[1], S[2], X[0])
    constant = lambda r, v: (a.mov(W[9], int.from_bytes(struct.pack("<f", v), "little")), a.fmov(r, W[9]))
    constant(S[3], -1 / 6), constant(S[4], -.5), constant(S[5], 1.)
    a.fmul(S[6], S[0], S[0])
    a.fmul(S[7], S[6], S[0])
    a.fmadd(S[7], S[7], S[3], S[0])   # sine
    a.fmadd(S[6], S[6], S[4], S[5])   # cosine
    a.fmul(S[16], S[1], S[6])
    a.fmadd(S[16], S[2], S[7], S[16])
    a.fmul(S[17], S[2], S[6])
    a.fmsub(S[17], S[1], S[7], S[17])
    a.fmul(S[18], S[16], S[16])       # back to unit length
    a.fmadd(S[18], S[17], S[17], S[18])
    a.fsqrt(S[18], S[18])
    a.fdiv(S[16], S[16], S[18])
    a.fdiv(S[17], S[17], S[18])
    a.stp(S[16], S[17], X[0])
    a.ret()
    # window_proc(window, message, key, state)
    a.put(a.window_proc)
    a.mov(X[9], NAMES["view"])
    other, no, space, tour, handled = (a.label(n) for n in ("pass_on", "not_key", "stop_time", "to_tour", "handled"))
    a.mov(W[10], 1)
    a.cmp(W[1], 2)
    a.b(no, "ne")
    leave = a.put("leave")
    a.str(W[10], X[9], QUIT)
    a.put(handled)
    a.mov(X[0], 0)
    a.ret()
    a.put(no)
    a.cmp(W[1], 0x100)
    a.b(other, "ne")
    a.tbnz(X[3], 30, handled)  # repeats of a held key
    a.cmp(W[2], 0x1B)
    a.b(leave, "eq")
    a.cmp(W[2], 0x20)
    a.b(space, "eq")
    a.cmp(W[2], ord("T"))
    a.b(tour, "eq")
    a.b(handled)
    a.put(space)
    a.ldr(W[11], X[9], PAUSED)
    a.eor(W[11], W[11], W[10])
    a.str(W[11], X[9], PAUSED)
    a.b(handled)
    a.put(tour)
    a.str(wzr, X[9], FREE)
    a.b(handled)
    a.put(other)
    a.mov(X[9], NAMES["DefWindowProcA"])
    a.ldr(X[16], X[9])
    a.br(X[16])


def steer(a):
    """Read mouse and keys into the free camera; x25 is the view block."""
    v = X[25]
    constant = lambda r, val: (a.mov(W[9], int.from_bytes(struct.pack("<f", val), "little")), a.fmov(r, W[9]))
    away, loose, looked = a.label("not_in_front"), a.label("button_up"), a.label("looked")
    a.driver("GetForegroundWindow")
    a.near(X[9], NAMES["hwnd"])
    a.ldr(X[9], X[9])
    a.cmp(X[0], X[9])
    a.b(away, "ne")
    a.mov(X[0], 1)
    a.bl(a.key)
    a.b(loose, "eq")
    a.driver("GetCursorPos", (sp, 64))
    a.ldp(W[10], W[11], sp, 64)
    a.ldp(W[12], W[13], v, MOUSE)
    a.stp(W[10], W[11], v, MOUSE)
    a.ldr(W[14], v, DRAG)
    a.mov(W[15], 1)
    a.str(W[15], v, DRAG)
    a.cbz(W[14], looked)  # first frame of a drag
    a.sub(W[22], W[12], W[10])
    a.sub(W[23], W[13], W[11])
    a.orr(W[9], W[22], W[23])
    a.cbz(W[9], looked)
    a.str(W[15], v, FREE)
    a.scvtf(S[0], W[22])
    constant(S[1], .0032)
    a.fmul(S[0], S[0], S[1])
    a.mov(X[0], v)
    a.bl(a.turn)
    a.ldr(D[8], v, PITCH)
    a.scvtf(S[0], W[23])
    constant(S[1], .0032)
    a.fmul(S[0], S[0], S[1])
    a.add(X[0], v, PITCH)
    a.bl(a.turn)
    a.ldr(S[0], v, PITCH + 4)
    constant(S[1], .06)
    a.fcmp(S[0], S[1])
    a.b(looked, "gt")
    a.str(D[8], v, PITCH)  # never over the top
    a.b(looked)
    a.put(loose)
    a.str(wzr, v, DRAG)
    a.put(looked)
    # Speed along right, up and forward from three pairs of keys.
    constant(S[9], 2.6 / 60)
    slow = a.label("slow")
    a.mov(X[0], 0x10)
    a.bl(a.key)
    a.b(slow, "eq")
    constant(S[9], 9. / 60)
    a.put(slow)
    a.mov(W[23], 0)
    for r, plus, minus in ((S[10], "D", "A"), (S[11], "E", "Q"), (S[12], "W", "S")):
        a.fmov(r, wzr)
        for k, sign in ((plus, a.fadd), (minus, a.fsub)):
            up_ = a.label("key_up")
            a.mov(X[0], ord(k))
            a.bl(a.key)
            a.b(up_, "eq")
            sign(r, r, S[9])
            a.mov(W[23], 1)
            a.put(up_)
    a.cbz(W[23], away)
    a.str(W[23], v, FREE)
    a.ldp(S[0], S[1], v, YAW)
    a.ldp(S[2], S[3], v, PITCH)
    a.ldp(S[4], S[5], v, EYE)
    a.ldr(S[6], v, EYE + 8)
    a.fmul(S[7], S[12], S[3])           # forward, level part
    a.fmadd(S[4], S[10], S[1], S[4])
    a.fmsub(S[4], S[7], S[0], S[4])
    a.fmadd(S[6], S[10], S[0], S[6])
    a.fmadd(S[6], S[7], S[1], S[6])
    a.fadd(S[5], S[5], S[11])
    a.fmadd(S[5], S[12], S[2], S[5])
    a.stp(S[4], S[5], v, EYE)
    a.str(S[6], v, EYE + 8)
    a.put(away)


def window(a):
    """Play the tour; w25 is 'f' to run free of the display."""
    a.put(a.window)
    k, step, fast, v = X[19], X[20], X[21], X[25]
    a.cmp(W[25], ord("f"))
    a.cset(W[21], "eq")
    a.adr(X[9], a.window_proc)
    a.near(X[10], NAMES["wndproc"])
    a.str(X[9], X[10])
    a.near(v, NAMES["view"])
    a.mov(X[0], L["show"])
    a.bl(a.run_script)
    a.mov(W[9], 1)
    a.str(W[9], v, QUIT + 4)  # frames go through aim()
    keep_sync = a.label("synchronized")
    a.cbz(fast, keep_sync)
    a.near(X[9], NAMES["show.present"])
    a.mov(X[10], 0x200)  # tearing allowed, no wait
    a.stp(xzr, X[10], X[9], 24)
    a.put(keep_sync)
    a.mov(k, 0)
    a.mov(step, 0)
    a.os("QueryPerformanceCounter", (sp, 88))
    top = a.put("window_frame")
    message, quiet = a.put("message"), a.label("no_message")
    a.add(X[22], HOTBASE, SCRATCH)
    a.driver("PeekMessageA", X[22], 0, 0, 0, 1)
    a.cbz(W[0], quiet)
    a.driver("TranslateMessage", X[22])
    a.driver("DispatchMessageA", X[22])
    a.b(message)
    a.put(quiet)
    go_on = a.label("go_on")
    a.ldr(W[9], v, QUIT)
    a.cbz(W[9], go_on)
    a.driver("cuCtxSynchronize")
    a.os("ExitProcess", 0)
    a.put(go_on)
    steer(a)
    a.mov(X[0], k)
    a.mov(X[1], step)
    a.bl(a.render)
    for n in ("map", "array", "copy", "unmap", "move", "present"):
        a.near(X[0], NAMES["show." + n])
        a.bl(a.kick)
        a.orr(W[27], W[27], W[0]) if n not in ("move", "present") else None
    a.cbnz(W[27], a.failed)
    # The next tour frame; after the last one the loop closes near frame 300.
    a.add(step, step, 1)
    stopped = a.label("stopped")
    a.ldr(W[9], v, PAUSED)
    a.cbnz(W[9], stopped)
    a.add(k, k, 1)
    a.mov(X[9], L["count"])
    a.mov(X[10], L["count"] - L["period"])
    a.cmp(k, X[9])
    a.csel(k, k, X[10], "lo")
    a.put(stopped)
    title(a, step)
    # Hold sixty tour frames per second on faster displays.
    a.cbnz(fast, top)
    wait = a.label("on_time")
    a.os("QueryPerformanceCounter", (sp, 80))
    a.ldp(X[9], X[10], sp, 80)
    a.mov(X[11], 61)
    a.udiv(X[11], X[26], X[11])
    a.add(X[11], X[11], X[10])      # when this frame may end
    a.str(X[9], sp, 88)
    a.subs(X[9], X[9], X[11])
    a.b(wait, "hs")
    a.str(X[11], sp, 88)
    a.str(X[9], sp, 72)             # negative: relative, in 100 ns
    a.near(X[9], NAMES["timer"])
    a.ldr(X[22], X[9])
    a.driver("SetWaitableTimer", X[22], (sp, 72), 0, 0, 0, 0)
    a.driver("WaitForSingleObject", X[22], 100)
    a.put(wait)
    a.b(top)


def title(a, step):
    """Once a second, the mean GPU time of the last 64 frames."""
    skip = a.label("same_title")
    a.tst(step, 63)
    a.b(skip, "ne")
    a.near(X[9], L["times"])
    a.fmov(S[0], wzr)
    a.sub(X[10], step, 66)
    a.mov(X[11], 64)
    total = a.put("sum_times")
    a.and_(X[12], X[10], 4095)
    a.add(X[12], X[9], X[12], 4)
    a.ldr(S[1], X[12], 8)
    a.fadd(S[0], S[0], S[1])
    a.add(X[10], X[10], 1)
    a.subs(X[11], X[11], 1)
    a.b(total, "ne")
    a.mov(W[9], int.from_bytes(struct.pack("<f", 100 / 64), "little"))
    a.fmov(S[1], W[9])
    a.fmul(S[0], S[0], S[1])
    a.fcvtzs(X[13], S[0])
    a.mov(X[14], 100)
    a.udiv(X[2], X[13], X[14])
    a.msub(X[3], X[2], X[14], X[13])
    a.add(X[22], HOTBASE, SCRATCH + 128)
    a.driver("wsprintfA", X[22], a.data("NePT Range 20 in PTX and ARM64    GPU %d.%02d ms", "title", 1), X[2], X[3])
    a.near(X[9], NAMES["hwnd"])
    a.ldr(X[9], X[9])
    a.driver("SetWindowTextA", X[9], X[22])
    a.put(skip)


def make(a):
    for n in ("kick", "mover", "print_text", "print_number", "print_ms", "run_script", "render", "failed", "no_pak", "usage", "parse", "dump", "window",
              "aim", "fixed_view", "key", "turn", "window_proc"):
        setattr(a, n, Label(n))
    entry = start(a)
    frame(a)
    camera(a)
    controls(a)
    boot_script(a)
    subroutines(a)
    return entry


if __name__ == "__main__":
    exe, a, size = build(make, IMPORTS, Host)
    title = ["NePT Range 20 host: Windows ARM64 PE32+ as machine code.",
             "No compiler, assembler, linker or runtime library. The GPU side is PTX.",
             f"{len(exe)} bytes, {size // 4} instructions. Written by host/range.py; host/build.py turns it back into range.exe."]
    text = hex_source(exe, a, size, title)
    assert from_hex(text) == exe
    if OUT.endswith("host"):
        open(os.path.join(HERE, "range.hex"), "w", newline="\n").write(text)
    open(os.path.join(OUT, "range.exe"), "wb").write(from_hex(text))
    print(f"range.exe {len(exe)} bytes, {size // 4} instructions")

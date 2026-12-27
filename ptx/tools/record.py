"""Record a frame as prebuilt GPU commands and replay it at native speed.

    python tools/record.py 6 222 280 714 1501 3072

The interpreted harness spends about 15 us preparing a launch, more than many
passes take. Replay makes one driver call per command, so the times are those
of the GPU. Columns: each pass between events, then the whole frame without.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import ctypes as C
import cudart
from fused import *
from cudart import P, SZ, U32, U64
from optixrt import FN


class Recorder:
    """Keeps every driver call of a frame with its arguments ready to go."""
    def __init__(self, r):
        self.r, self.log, self.name, self.types = r, None, "?", {}
        run, shoot, build, call = r.run, r.shoot, r.rt._build, r.rt.call
        launch_kernel = cudart.cu.cuLaunchKernel

        def named(name, f, *a):
            keep, self.name = self.name, name
            f(*a)
            self.name = keep

        def launch(f, grid, block, params, stream=None):
            buf, size = C.create_string_buffer(params, len(params)), SZ(len(params))
            extra = (P * 5)(1, C.cast(buf, P), 2, C.cast(C.pointer(size), P), 0)
            args = (f, *(U32(int(x)) for x in (*grid, *block)), U32(0), stream, None, extra)
            self.emit(launch_kernel, args, (buf, size, params))

        def rt_call(name, *a, **k):
            if self.log is None or name not in ("launch", "accelBuild"):
                return call(name, *a, **k)
            a = tuple(U32(x) if isinstance(x, int) else x for x in a)
            if name == "accelBuild":  # the options buffer is reused with another operation
                a = (*a[:2], C.create_string_buffer(a[2].raw, len(a[2])), *a[3:])
            types = tuple(type(x) if type(x) in (U64, SZ, U32) else P for x in a)
            if (name, types) not in self.types:
                self.types[name, types] = C.WINFUNCTYPE(C.c_int, *types)(r.rt.table[FN[name]])
            self.emit(self.types[name, types], a, None)

        r.cu.launch, r.rt.call = launch, rt_call
        r.run = lambda e, g, x=None: named(e, run, e, g, x)
        r.shoot = lambda e, *a: named(e, shoot, e, *a)
        r.rt._build = lambda a, *b: named(self.accel(a), build, a, *b)

    def emit(self, f, args, keep):
        if self.log is not None:
            self.log.append((self.name, f, args, keep))
        if f(*args):
            raise RuntimeError(self.name)

    def accel(self, a):
        r = self.r
        return "ias" if a is r.ias or r.ias is None else "weapon refit" if a is r.gas else "cloth refit" if a is r.accels[1000] else "accel"

    def frame(self, f):
        self.r.load_state(f - 1)
        self.log = []
        self.r.frame(f)
        out, self.log = self.log, None
        return out


def replay(cu, commands):
    for _, f, a, _ in commands:
        f(*a)


def measure(cu, commands, rounds=12, batch=4):
    replay(cu, commands)
    cu.sync()
    total = np.median([cu.time(lambda: [replay(cu, commands) for _ in range(batch)]) / batch for _ in range(rounds)])
    spans = []
    marks = [cu.event() for _ in range(len(commands) + 1)]
    for _ in range(rounds):
        cudart.cuEventRecord(marks[0], None)
        for (_, f, a, _), m in zip(commands, marks[1:]):
            f(*a)
            cudart.cuEventRecord(m, None)
        cu.sync()
        spans.append([cu.elapsed(a, b) for a, b in zip(marks, marks[1:])])
    for m in marks:
        cudart.cuEventDestroy(m)
    out = {}
    for (n, *_), t in zip(commands, np.median(spans, 0)):
        k = "cloth" if n in OTHER or n.startswith("panel") else n
        out[k] = out.get(k, 0) + float(t)
    return total, out


if __name__ == "__main__":
    frames = list(map(int, sys.argv[1:])) or [6, 222, 280, 714, 1501, 3072]
    r = FusedRenderer()
    r.load_state(5)
    r.frame(6)
    rec = Recorder(r)
    rows = {f: measure(r.cu, c) + (len(c),) for f in frames for c in [rec.frame(f)]}
    names = list(dict.fromkeys(k for _, o, _ in rows.values() for k in o))
    print(f"{'pass':18s}" + "".join(f"{f:>8d}" for f in frames) + f"{'mean':>9s}")
    for k in names:
        v = [rows[f][1].get(k, 0) for f in frames]
        print(f"{k:18s}" + "".join(f"{x:8.3f}" for x in v) + f"{np.mean(v):9.3f}")
    for label, v in (("sum of passes", [sum(rows[f][1].values()) for f in frames]), ("whole frame", [rows[f][0] for f in frames])):
        print(f"{label:18s}" + "".join(f"{x:8.3f}" for x in v) + f"{np.mean(v):9.3f}")
    print(f"{'commands':18s}" + "".join(f"{rows[f][2]:8d}" for f in frames))

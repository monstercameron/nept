"""Residual history and step time of each method on one frame. Usage: python probe.py [seconds] KIND/SEED ..."""
import faulthandler
import sys
import time

import torch

from fld import cold, hierarchy, relative_residual
from kernels import Multigrid, RedBlack, Solver
from light import direct
from scenes import Scene

faulthandler.dump_traceback_later(100, exit=True)
budget, dev = float(sys.argv[1]), torch.device("cuda")
METHODS = [RedBlack(w) for w in (1., 1.2, 1.4)]+[
    Multigrid(a, a, w, frozen=f, damp=d) for f in (False, True) for a, w, d in ((1, 1., 1.), (2, 1., 1.), (2, 1., .7), (3, .8, 1.))]
for name in sys.argv[2:]:
    kind, seed = name.split("/")
    s = Scene(kind, int(seed), dev)
    st, sa = s.medium(8)
    q = s.albedo*st*direct(st, s.lamps(8))
    print(f"\n{name} peak {st.max():.2f}/m albedo {s.albedo:.2f}")
    a, b, c = (v.double() for v in (st, sa, q))
    for dtype in (torch.float64, torch.float32):
        a, b, c = (v.to(dtype) for v in (a, b, c))
        solver = Solver(st.shape[2:], dev, dtype)
        solver.medium(a, b)
        for m in METHODS if dtype == torch.float64 else METHODS[::3]:
            phi, n, marks = cold(c), 0, []
            m.steps(solver, cold(c), c, 2)
            torch.cuda.synchronize()
            spent = 0.
            while spent < budget and n < 100000:
                k = max(1, n)
                t = time.perf_counter()
                m.steps(solver, phi, c, k)
                torch.cuda.synchronize()
                spent += time.perf_counter()-t
                n += k
                r = solver.relative(phi, c)
                marks.append(f"{n}:{r:.0e}")
                if r < 1e-11 or not r < 1e9:
                    break
            check = relative_residual(hierarchy(a, b)[0], phi, c)
            print(str(dtype)[6:], m.name, getattr(m, "pre", ""), m.omega, getattr(m, "damp", ""), f"{1e3*spent/n:.3f}ms", *marks,
                  f"torch {check:.0e} max {phi.max():.4g}", flush=True)

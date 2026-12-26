"""Cost of everything that must be rebuilt when surfaces change, and of single kernels."""
import json
import sys

import torch

import scenes as sc
from heldout import Case
from runtime import METHODS, Runtime


def gpu(fn, n=9):
    t = []
    for _ in range(n):
        torch.cuda.synchronize()
        a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        a.record()
        fn()
        b.record()
        b.synchronize()
        t.append(a.elapsed_time(b))
    t = sorted(t[2:])
    return round(t[len(t)//2], 3)


@torch.no_grad()
def run(layout, grid):
    f = grid//9
    case = Case(layout, 10138, f, coarse=())
    r = Runtime(case, nets=("net",))
    n, b, x = r.n, r.b, case.lamp(0).contiguous()
    y, d = torch.empty_like(x), torch.rand_like(x)
    cells = torch.rand(r.cells, 3, device="cuda")
    times = {"setup: trace ray list (all methods)": gpu(lambda: sc.ray_list(case.scene, f)),
             "setup: sort ray list (all methods, optional)": gpu(r.sort_rays, 5),
             "setup: room-wide shape gather (exact-3 and later)": gpu(lambda: r.trace(r.shape, y)),
             "setup: hit table (cell methods)": gpu(r.build_table),
             "setup: cell inverse, 3 channels (cells_*, twolevel)": gpu(r.build_inverse),
             "full gather, unsorted": gpu(lambda: sc.res.launch(r.gather, n, case.hits, d, y, r.spp)),
             "full gather, sorted": gpu(lambda: r.trace(d, y)),
             "cell gather from table": gpu(lambda: r.run("gather_cells", n, r.table, cells, y, n)),
             "reductions for the 3x3 system": gpu(lambda: r.run("accumulate", n, r.rho, d, d, y, r.a_shape, b.ap, b.partial, n)),
             "step and measured objective": gpu(lambda: r.run("advance", n, b.alpha, r.rho, b.r, d, y, r.shape, r.a_shape, b.p, b.ap, b.partial3, n)),
             "network proposal": gpu(lambda: r.proposal("full", "net", 0)),
             "coarse proposal": gpu(lambda: r.proposal("full", "two_level", 0))}
    memory = {"ray list MB": case.hits.nbytes/1e6, "hit table MB": r.table.nbytes/1e6, "inverse MB": r.inverse.nbytes/1e6}
    out = dict(layout=layout, grid=grid, patches=n, cells=r.cells, ms=times, memory=memory)
    print(json.dumps(out, indent=1), flush=True)
    (sc.HERE/"results"/f"setup_{layout}_{grid}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sc.res.initialize()
    for g in map(int, sys.argv[1:] or (72, 144)):
        run("doorway", g)

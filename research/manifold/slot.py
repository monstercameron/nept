"""Runs the whole experiment inside an exclusive time slot. Usage: slot.py MINUTES [LAST_STAGE]

Stages run strictly one after another, one process at a time. The GPU is hidden. At the deadline the running stage and its
children are ended and nothing new starts. Finished stages are skipped, so a later slot continues here.
"""
import os
import subprocess
import sys
import time

from scenes import HERE, ROOT, build

OUT = ROOT / ".research" / "manifold"
ONE = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")} | {"CUDA_VISIBLE_DEVICES": "-1"}
THREE = ONE | {"OMP_NUM_THREADS": "3"}
SECONDS = 45  # training limit per network
ORDER = ("mirror", "water", "caustic", "glints", "lens", "frosted", "pool", "slabs")


def stages():
    for c in ("Geometry", "Validity"):
        yield f"tests_{c}", ["-m", "unittest", "-v", f"test_manifold.{c}"], ONE
    for s in ORDER:  # small cases first
        yield f"classical_{s}", ["classical.py", s], ONE
    yield "tests_Learned", ["-m", "unittest", "-v", "test_manifold.Learned"], ONE  # first stage that loads torch
    for a in ("seed", "local", "step"):
        yield f"train_{a}", ["train.py", a, str(SECONDS), "0"], THREE
    for s in ("glints", "mirror", "frosted", "caustic", "pool"):  # first slot
        yield f"bench_{s}", ["bench.py", s, "0"], ONE
    # Second slot. Weights "1" are the best warm start trained 210 s instead of 45 s.
    yield "train_local_1", ["train.py", "local", "210", "1"], THREE
    for s, v in (("pool", .05), ("glints", .05), ("caustic", .15)):
        yield f"motion_{s}", ["motion.py", s, str(v), "1", "local"], ONE
    for s in ("pool", "frosted"):
        yield f"bench_{s}_1", ["bench.py", s, "1", "local"], ONE
    for s in ("glints", "slabs", "lens", "water"):
        yield f"bench_{s}_1", ["bench.py", s, "1", "local"], ONE
    yield "train_grad", ["train.py", "grad", str(SECONDS), "0"], THREE
    yield "iterate", ["iterate.py", "0"], THREE
    # Third slot: native code changed, so every test runs again, then the residual-only optimizer is timed.
    for c in ("Geometry", "Validity", "Learned"):
        yield f"tests_{c}_native_grad", ["-m", "unittest", "-v", f"test_manifold.{c}"], ONE
    yield "train_grad16", ["train.py", "grad16", "90", "0"], THREE
    for s in ("mirror", "pool", "caustic", "glints", "frosted", "water", "lens", "slabs"):
        yield f"bench_{s}_grad", ["bench.py", s, "0", "grad,grad16"], ONE


def main(minutes, last):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    build()
    for name, command, env in stages():
        done = OUT / f"{name}.done"
        if not done.exists():
            begin = time.time()
            with open(OUT / f"{name}.log", "w", encoding="utf8") as log:
                p = subprocess.Popen([sys.executable, "-B", *command], cwd=HERE, env=os.environ | env, stdout=log, stderr=subprocess.STDOUT)
                try:
                    p.wait(max(.1, t0 + 60 * minutes - time.time()))
                except subprocess.TimeoutExpired:
                    print(f"DEADLINE during {name}; it will run again next time", flush=True)
                    return 2
                finally:
                    if p.poll() is None:  # the venv launcher starts a second python.exe, so end the tree
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            if p.returncode:
                print(f"FAILED {name}, exit code {p.returncode}; see {OUT / name}.log", flush=True)
                return 1
            done.write_text(f"{time.time() - begin:.1f}")
            print(f"{name}: {time.time() - begin:.1f}s, slot used {time.time() - t0:.0f}s", flush=True)
        if name == last:
            break
    print(f"finished in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None))

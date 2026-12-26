"""Runs the whole experiment inside an exclusive time slot. Usage: slot.py MINUTES [LAST_STAGE]

Stages run one after another. Nothing that is timed ever runs next to anything else; only the unit tests
use up to three single-thread processes. The GPU is hidden. At the deadline the running stage and its
children are ended and nothing new starts. Finished stages are skipped, so a later slot continues here.
"""
import os
import subprocess
import sys
import time

from scenes import HARD, HERE, ROOT, SCENES, build

OUT = ROOT / ".research" / "manifold"
ONE = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")} | {"CUDA_VISIBLE_DEVICES": "-1"}
THREE = ONE | {"OMP_NUM_THREADS": "3"}
SECONDS = 60  # training limit per network


def stages():
    yield "tests", [["-m", "unittest", "-v", f"test_manifold.{c}"] for c in ("Geometry", "Validity", "Learned")], ONE
    for s in SCENES:
        yield f"classical_{s}", [["classical.py", s]], ONE
    for a in ("seed", "local", "step", "grad"):
        yield f"train_{a}", [["train.py", a, str(SECONDS), "0"]], THREE
    yield "iterate", [["iterate.py", "0"]], THREE
    for s in (*HARD, *[s for s in SCENES if s not in HARD]):
        yield f"bench_{s}", [["bench.py", s, "0"]], ONE
    for s, v in (("caustic", .05), ("glints", .05), ("frosted", .05), ("slabs", .05)):
        yield f"motion_{s}", [["motion.py", s, str(v), "0"]], ONE


def end(children):
    for p in children:
        if p.poll() is None:  # the venv launcher starts a second python.exe, so end the tree
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)


def main(minutes, last):
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    build()
    for name, commands, env in stages():
        done = OUT / f"{name}.done"
        if not done.exists():
            begin, logs, children = time.time(), [], []
            try:
                for i, c in enumerate(commands):
                    logs.append(open(OUT / f"{name}_{i}.log", "w", encoding="utf8"))
                    children.append(subprocess.Popen([sys.executable, "-B", *c], cwd=HERE, env=os.environ | env,
                                                     stdout=logs[-1], stderr=subprocess.STDOUT))
                for p in children:
                    p.wait(max(.1, t0 + 60 * minutes - time.time()))
            except subprocess.TimeoutExpired:
                print(f"DEADLINE during {name}; it will run again next time", flush=True)
                return 2
            finally:
                end(children)
                for f in logs:
                    f.close()
            if any(p.returncode for p in children):
                print(f"FAILED {name}, exit codes {[p.returncode for p in children]}; see {OUT / name}_*.log", flush=True)
                return 1
            done.write_text(f"{time.time() - begin:.1f}")
            print(f"{name}: {time.time() - begin:.1f}s, slot used {time.time() - t0:.0f}s", flush=True)
        if name == last:
            break
    print(f"finished in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None))

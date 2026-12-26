"""Runs the study inside an exclusive time slot. Usage: slot.py MINUTES [LAST_STAGE], or slot.py MINUTES confirm

Stages run one after another in a single process each, on one CPU thread, with the GPU hidden. At the deadline the running
stage is ended. Finished stages are skipped, so a later slot continues. The default run stops after the gate.
Confirmation seeds are only used by `confirm`, which needs a gate report and a committed folder.
"""
import os
import subprocess
import sys
import time

from common import CONFIRM, GATE, HERE, OUT, TUNE, build
from experiment import ARMS, SETTINGS

ONE = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")} | {"CUDA_VISIBLE_DEVICES": "-1"}


def stages(confirm):
    split, scenes = ("confirm", CONFIRM) if confirm else ("gate", GATE)
    if not confirm:
        for c in ("Physics", "Photons", "Metrics", "Rules"):
            yield f"tests_{c}", ["-m", "unittest", "-v", f"test_photon.{c}"]
        yield "precision", ["experiment.py", "precision"]
        for kind, seed in TUNE:
            yield f"refs_{kind}_{seed}", ["experiment.py", "refs", kind, str(seed)]
        for setting in SETTINGS:
            for arm in ARMS:
                yield f"tune_{arm}_{setting}", ["experiment.py", "tune", arm, setting]
    for kind, seed in scenes:
        yield f"refs_{kind}_{seed}", ["experiment.py", "refs", kind, str(seed)]
    for setting in SETTINGS:
        for kind in dict(scenes):
            yield f"{split}_{setting}_{kind}", ["experiment.py", "evaluate", split, setting, kind]
        if not confirm:
            yield f"drift_{setting}", ["experiment.py", "drift", setting]
    yield f"{split}_report", ["experiment.py", "report", split]


def main(minutes, last):
    t0, confirm = time.time(), last == "confirm"
    if confirm:
        dirty = subprocess.run(["git", "status", "--porcelain", "."], cwd=HERE, capture_output=True, text=True, check=True).stdout
        if dirty or not (OUT / "gate_report.json").exists():
            print("Confirmation needs a gate report and a committed folder.")
            return 1
    logs = OUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    build()
    for name, command in stages(confirm):
        done = logs / f"{name}.done"
        if not done.exists():
            left, begin = t0 + 60 * minutes - time.time(), time.time()
            if left <= 1:
                print(f"DEADLINE before {name}", flush=True)
                return 2
            with open(logs / f"{name}.txt", "w", encoding="utf8") as log:
                p = subprocess.Popen([sys.executable, "-B", *command], cwd=HERE, env=os.environ | ONE, stdout=log, stderr=subprocess.STDOUT)
                try:
                    p.wait(left)
                except subprocess.TimeoutExpired:
                    print(f"DEADLINE during {name}; it will run again next time", flush=True)
                    return 2
                finally:
                    if p.poll() is None:  # the venv launcher starts a second python.exe, so end the tree
                        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            if p.returncode:
                print(f"FAILED {name}, exit code {p.returncode}; see {name}.txt", flush=True)
                return 1
            done.write_text(f"{time.time() - begin:.1f}")
            print(f"{name}: {time.time() - begin:.1f}s, slot used {time.time() - t0:.0f}s", flush=True)
        if name == last:
            break
    print(f"finished in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(float(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None))

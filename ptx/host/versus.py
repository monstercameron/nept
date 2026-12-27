"""The PTX host against the WebGPU renderer, alternating: python host/versus.py <rounds> [warmup] [frames]

WebGPU runs twice: with an unlimited queue, which is its best throughput, and
with two frames in flight, which is how the host runs and what a game would do.
Frame times inside an unlimited queue mean nothing, so only its rate counts."""
import json, os, subprocess, sys
import numpy as np
import times

DEMO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "demo")


def webgpu(warmup, frames, depth):
    out = subprocess.run(["node", "../ptx/tools/baseline.mjs", str(warmup), str(frames)], cwd=DEMO, capture_output=True, text=True,
                         env={**os.environ, "DEPTH": str(depth)})
    line = [x for x in out.stdout.splitlines() if x.startswith("RESULT ")]
    if not line:
        raise SystemExit(out.stdout[-2000:] + out.stderr[-2000:])
    r = json.loads(line[0][7:])
    return np.array(r["times"]), r["submit"]


if __name__ == "__main__":
    rounds, warmup, frames = (list(map(int, sys.argv[1:])) + [3, 60, 3540][len(sys.argv) - 1:])[:3]
    log = []
    for k in range(rounds):
        got = {}
        order = [("webgpu queue", 1000), ("webgpu two", 2), ("ptx", 2)]
        for who, depth in order if k % 2 == 0 else order[::-1]:
            if who == "ptx":
                wall, _, submit = times.run(warmup, frames)
                got[who] = wall, submit.mean()
            else:
                got[who] = webgpu(warmup, frames, depth)
        for who, (t, s) in got.items():
            print(f"  {who:12s} {1000 / t.mean():6.1f} FPS  frame mean {t.mean():6.3f}  median {np.median(t):6.3f}  "
                  f"p95 {np.percentile(t, 95):6.3f}  p99 {np.percentile(t, 99):6.3f} ms  submit {s:.3f} ms", flush=True)
        log.append({w: dict(submit=float(s), times=[round(float(x), 4) for x in t]) for w, (t, s) in got.items()})
    for who in ("webgpu queue", "webgpu two"):
        r = [np.mean(x[who]["times"]) / np.mean(x["ptx"]["times"]) for x in log]
        print(f"PTX against {who}: median {np.median(r):.3f}x [{min(r):.3f}..{max(r):.3f}]")
    json.dump(log, open(os.path.join(times.HOST, "..", "versus.json"), "w"))

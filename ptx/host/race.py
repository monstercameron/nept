"""Race two or more builds, interleaved: python host/race.py <warmup> <frames> <rounds> host other ..."""
import os, sys
import numpy as np
import times

if __name__ == "__main__":
    warmup, frames, rounds = map(int, sys.argv[1:4])
    builds = sys.argv[4:]
    got = {b: [] for b in builds}
    for k in range(rounds):
        for b in builds if k % 2 == 0 else builds[::-1]:
            times.HOST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", b)
            wall, gpu, submit = times.run(warmup, frames)
            got[b].append((wall.mean(), np.median(wall), submit.mean()))
    base = np.array(got[builds[0]])
    for b in builds:
        v = np.array(got[b])
        ratio = v[:, 0] / base[:, 0]
        print(f"{b:12s} frame {np.median(v[:, 0]):6.3f} ms (best {v[:, 0].min():6.3f}), median frame {np.median(v[:, 1]):6.3f}, submit {np.median(v[:, 2]):5.3f}, "
              f"against {builds[0]} {np.median(ratio):.4f} [{ratio.min():.3f}..{ratio.max():.3f}]")

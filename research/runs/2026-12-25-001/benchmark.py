"""Warm, synchronized end-to-end Python solver timings for the default run."""
import csv
import json
import statistics
from pathlib import Path
from time import perf_counter

import torch

from experiment import dataset
from solver import NePT, iterate


@torch.no_grad()
def main():
    out = Path("results")
    run = json.loads((out/"run.json").read_text())
    device = run["device"]
    if device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    data, _, _ = dataset(9, 16, 4096, run["seed"]+10000, device)
    methods = {name: name for name in ("bounce", "uniform", "anderson", "damped")}
    for name in ("nept", "noisy"):
        net = NePT(stochastic=name == "noisy").to(device).eval()
        net.load_state_dict(torch.load(out/f"{name}.pt", weights_only=True, map_location=device))
        methods[name] = net

    def sync():
        if device.startswith("cuda"):
            torch.cuda.synchronize()

    with (out/"timing.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rays", "method", "steps", "median_ms_per_batch"])
        for rays, steps in [(0, 4), (0, 8), (run["rays"], 16)]:
            for name, method in methods.items():
                if not rays and name in ("damped", "noisy"):
                    continue
                times = []
                for trial in range(13):
                    sync()
                    start = perf_counter()
                    for x in iterate(*data, method, steps, rays, trial):
                        pass
                    sync()
                    times.append(1000*(perf_counter()-start))
                ms = statistics.median(times[3:])
                writer.writerow([rays, name, steps, ms])
                print(f"{rays:2d} samples, {steps:2d} steps, {name:10s} {ms:7.2f} ms")


if __name__ == "__main__":
    main()

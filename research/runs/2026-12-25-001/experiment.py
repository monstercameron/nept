"""Run from NePT with python experiment.py. See README for the evaluation protocol."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image

from rooms import Room
from solver import NePT, indirect, iterate, reference, relative, train


def dataset(n, count, spp, seed, device):
    rooms = [Room(n, seed+i, device) for i in range(count)]
    f = torch.stack([r.transport(spp) for r in rooms])
    materials = [r.material(seed+1000+i, bright=i%2 == 1) for i, r in enumerate(rooms)]
    rho, e = [torch.stack(items) for items in zip(*materials)]
    return (f, rho, indirect(f, rho, e)), rooms[-1], e[-1]


def save_image(path, light, camera):
    # Fixed exposure and tone mapping across all images.
    im = light[camera].clamp_min(0)
    data = ((im/(1+im))**(1/2.2) * 255).round().byte().cpu().numpy()
    Image.fromarray(data).save(path)


@torch.no_grad()
def evaluate(model, noisy, data, room, emission, args):
    f, rho, direct = data
    ref = reference(*data)
    camera = room.camera()
    save_image(args.out/"reference.png", ref[-1]+emission, camera)
    rows = []
    for rays in [0, args.rays]:
        methods = [("bounce", "bounce"), ("uniform", "uniform"),
                   ("anderson", "anderson"), ("nept", model)]
        if rays:
            methods.extend([("damped", "damped"), ("noisy", noisy)])
        for label, method in methods:
            series = []
            for rep in range(args.repeats if rays else 1):
                trajectory = list(iterate(f, rho, direct, method, args.steps, rays,
                                          args.seed + 30000 + rep))
                for k, x in enumerate(trajectory, 1):
                    err = relative(x-ref, ref)
                    residual = relative(direct + rho*torch.bmm(f, x) - x, direct)
                    series.append(torch.stack([err, residual], -1))
                    if k == 4 and rep == 0 and not rays:
                        save_image(args.out/f"{label}_4.png", x[-1]+emission, camera)
            values = torch.stack(series).view(-1, args.steps, len(f), 2).cpu()
            if not torch.isfinite(values).all():
                raise RuntimeError(f"Nonfinite result for {label}")
            for rep, run in enumerate(values):
                for k, step in enumerate(run, 1):
                    for scene, (err, res) in enumerate(step.tolist()):
                        rows.append([rays, label, rep, k, scene, err, res])
            errors = values[..., 0].mean((0, 2))
            print(f"{rays:3d} {label:10s} " + " ".join(
                f"k={k} {errors[k-1].item():.4%}" for k in [1, 2, 4, 8, 16, 32] if k <= args.steps))
    with (args.out/"metrics.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rays", "method", "repeat", "step", "scene", "relative_error", "relative_residual"])
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--updates", type=int, default=250)
    p.add_argument("--horizon", type=int, default=6)
    p.add_argument("--noisy-horizon", type=int, default=16)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--rays", type=int, default=32)
    p.add_argument("--repeats", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--load", type=Path)
    args = p.parse_args()
    if min(args.steps, args.rays, args.repeats, args.horizon, args.noisy_horizon, args.updates) < 1:
        p.error("All counts must be positive")
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 6))
    args.out.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    print(torch.__version__, args.device, flush=True)
    if args.load:
        model = NePT().to(args.device).eval()
        noisy = NePT(stochastic=True).to(args.device).eval()
        for net, file in [(model, "nept.pt"), (noisy, "noisy.pt")]:
            net.load_state_dict(torch.load(args.load/file, weights_only=True, map_location=args.device))
    else:
        training, _, _ = dataset(6, 32, 1024, args.seed, args.device)
        model = train(training, args.updates, args.horizon)
        torch.save(model.state_dict(), args.out/"nept.pt")
        print("Training on sampled indirect transport", flush=True)
        noisy = train(training, args.updates, args.noisy_horizon, args.rays, args.seed+20000)
        torch.save(noisy.state_dict(), args.out/"noisy.pt")
    print("Evaluating both models", flush=True)
    test = dataset(9, 16, 4096, args.seed + 10000, args.device)
    evaluate(model, noisy, *test, args)
    meta = dict(vars(args), torch=torch.__version__, seconds=perf_counter()-start,
                hardware=torch.cuda.get_device_name() if args.device == "cuda" else "cpu")
    (args.out/"run.json").write_text(json.dumps(meta, default=str, indent=2))
    print(f"Completed in {meta['seconds']:.1f}s")


if __name__ == "__main__":
    main()

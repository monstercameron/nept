"""Fit compact per-pixel sampling networks on the original temporal training split."""
import json
from pathlib import Path

import torch
from torch import nn

from reconstruct import training_data

OUT = Path(__file__).resolve().parent / "shape_results"
SHAPES = [(), *((n,) for n in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64)),
          (2,2), (4,2), (4,4), (4,8), (8,2), (8,4), (8,8), (8,16), (12,6),
          (16,4), (16,8), (16,16), (24,8), (24,12), (32,8), (32,16), (32,32),
          (64,16), (64,32), (4,4,4), (8,4,8), (8,8,4), (8,8,8), (16,8,4),
          (16,8,16), (16,16,8), (32,16,8), (32,8,32), (32,32,16), (64,32,16),
          (8,8,8,8), (16,16,8,4), (32,16,16,8)]


def expand(x, inputs):
    if inputs == 4:
        return x
    rough, cosine, _, alignment = x.unbind(1)
    return torch.cat([x, torch.stack([rough*alignment, alignment.square(),
                     5*torch.relu(alignment-.8), cosine.square()], 1)], 1)


def network(dims):
    layers = []
    for a,b in zip(dims, dims[1:]):
        layers.extend([nn.Linear(a,b), nn.ReLU()])
    return nn.Sequential(*layers[:-1])


def fit(dims, data, valid):
    torch.manual_seed(411)
    net = network(dims).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=.015, capturable=True, fused=True)

    def step():
        opt.zero_grad(set_to_none=True)
        batch = data[torch.randint(len(data), (4096,), device="cuda")]
        pred = net(batch[:, :-1]).flatten()
        loss = nn.functional.smooth_l1_loss(pred, batch[:, -1], beta=3.)
        loss.backward()
        opt.step()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            step()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        step()
    for _ in range(1195):
        graph.replay()
    with torch.no_grad():
        score = net(valid[:, :-1]).flatten()
        truth = valid[:, -1]
        weights = torch.cat([p.flatten() for p in net.parameters()]).cpu()
        assert torch.isfinite(weights).all()
        return weights, dict(dims=dims, params=len(weights),
            mae=(score-truth).abs().mean().item(), rmse=(score-truth).square().mean().sqrt().item(),
            negative_fraction=(score<0).float().mean().item())


def run():
    OUT.mkdir(exist_ok=True)
    data, valid = training_data()
    report, models = {}, {}
    for inputs in [4,8]:
        def features(batch):
            return torch.cat([expand(batch[:, :4], inputs), batch[:, 4:]], 1)
        x, y = features(data), features(valid)
        for hidden in SHAPES:
            dims = (inputs, *hidden, 1)
            name = "_".join(map(str, dims))
            weights, metrics = fit(dims, x, y)
            models[name] = weights
            report[name] = metrics
            print(name, len(weights), round(metrics["mae"], 3), flush=True)
        torch.save(models, OUT/"weights.pt")
        (OUT/"fit.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run()

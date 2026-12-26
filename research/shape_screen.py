"""Screen the learned policies using cached ray prefixes and real temporal reconstruction."""
import json
import torch

from adaptive import camera, compile_view
from cornell import Cornell, display_rgb, launch, network
from motion_model import load, prepare, update
from moving_objects import make_lamp, lamp_position, pose, solve
from reconstruct import Reconstruction, SIZE, compile_kernels
from shape_train import OUT, expand, network as sampler


def load_models():
    return torch.load(OUT/"weights.pt", map_location="cuda", weights_only=True)


def predictor(key, weights):
    dims = tuple(map(int, key.split("_")))
    net = sampler(dims).cuda()
    torch.nn.utils.vector_to_parameters(weights, net.parameters())
    return lambda x: net(expand(x, dims[0])).flatten()


def frames():
    s = Cornell(8, 1024)
    s.setup()
    d = Reconstruction(s, compile_kernels())
    d.training = True
    d.features = torch.empty_like(d.projected)
    model = network()
    lamp = make_lamp(s)
    coeff = prepare(load(), s.rho)
    ref_view = camera(s, compile_view(), 4096)
    sequence = s.sequence
    independent = torch.quasirandom.SobolEngine(4, scramble=True, seed=4991).draw(4096).cuda()
    records = []
    for start in (27, 52, 101):
        d.reset()
        for j in range(8):
            i = start+j
            s.balls.copy_(torch.tensor(pose(i, "all"), device="cuda"))
            s.scene[2,2] = 2/9 + lamp_position(i)/144
            s.rebuild()
            e = lamp(lamp_position(i))
            if j == 0:
                older = x = list(solve(s.transport, s.rho, e, model, 12))[-1]
                d.prev.copy_(s.balls)
                d.light.copy_(s.scene[2,2])
            older, x = x, update(s.transport, s.rho, e, x, older, coeff)
            d.phase.fill_(i-1)
            cache = x/s.rho
            d.plan(0, True)
            ids = torch.where(((d.tags > 0) & (d.tags != 3)).flatten())[0]
            row = dict(features=d.features.view(-1,4)[ids], ids=ids,
                       baseline=d.budget.flatten()[ids], first=j==0,
                       light=d.light.clone(), scene=s.scene.clone(), tags=d.tags.clone(),
                       coords=d.projected.clone(), prev_tags=d.old_tags.clone())
            # Each tier includes the same optional motion boost. All methods
            # get the same deterministic sample prefixes and scene history.
            colors, budgets = [], []
            for n in (32,64,96,128):
                d.plan(n, True)
                launch(d.k["sample_view"], (SIZE*SIZE+7)//8, s.scene, s.balls, s.geom.lut,
                       cache, d.raw, s.sequence, s.factor, SIZE, SIZE, d.tags, d.budget, d.phase)
                colors.append(d.raw.view(-1,3)[ids])
                budgets.append(d.budget.flatten()[ids])
            row["colors"] = torch.stack(colors)
            row["boost"] = budgets[0]-32
            if j >= 5:
                ref = list(solve(s.transport, s.rho, e, model, 24))[-1]
                s.sequence = independent
                row["target"] = display_rgb(ref_view(SIZE, 4096, ref/s.rho)).float()
                s.sequence = sequence
            d.old_tags.copy_(d.tags)
            d.prev.copy_(s.balls)
            d.light.copy_(s.scene[2,2])
            records.append(row)
        print("screen segment", start, flush=True)
    return d, records


@torch.no_grad()
def run():
    d, records = frames()
    d.raw.zero_()
    new = torch.empty_like(d.history)
    for r in records:
        r["pixels"] = torch.arange(len(r["ids"]), device="cuda")
    def evaluate(scores, gain):
        values, errors, changes = [], [], []
        for r, score in zip(records, scores):
            if r["first"]:
                d.history.zero_()
                prior = None
            ids = r["ids"]
            if score is None:
                tier = (r["baseline"]-r["boost"])//32-1
            else:
                v = score*gain
                tier = (v>4).int()+(v>9).int()+(v>16).int()
            values.append(((tier+1)*32+r["boost"]).float().mean())
            d.raw.view(-1,3)[ids] = r["colors"][tier.long(), r["pixels"]]
            launch(d.k["resolve_view"], d.blocks, d.raw, r["tags"], r["coords"],
                   d.history, r["prev_tags"], new, SIZE, SIZE, 1, 1, r["scene"], r["light"], d.reuse)
            d.history.copy_(new)
            if "target" in r:
                # Pixels outside rough interiors are identical across policies.
                # Compare differences on the common interior of adjacent poses.
                diff = display_rgb(new).float() - r["target"]
                errors.append(diff.view(-1,3)[ids].square().mean().sqrt())
                if prior is not None:
                    same = (r["tags"].flatten()[ids] == r["prev_tags"].flatten()[ids]).float()
                    delta = (diff-prior).view(-1,3)[ids]
                    changes.append(((delta.square().mean(1)*same).sum()/same.sum()).sqrt())
                prior = diff
        return torch.stack([torch.stack(z).mean() for z in (values,errors,changes)])
    rows = []
    def record(key, gain, values):
        rows.append(dict(name=key,gain=gain,spp=values[0],rough=values[1],change=values[2]))
    record("baseline", 1, evaluate([None]*len(records), 1).tolist())
    print(rows[0], flush=True)
    features = torch.cat([r["features"] for r in records])
    counts = [len(r["ids"]) for r in records]
    gains = [.55,.7,.85,1.,1.15,1.3,1.5,1.8]
    for i,(key, weights) in enumerate(load_models().items()):
        scores = predictor(key, weights)(features).split(counts)
        results = torch.stack([evaluate(scores, scale) for scale in gains]).tolist()
        for scale, values in zip(gains, results):
            record(key, scale, values)
        if i%10 == 9:
            print(i+1, "architectures screened", flush=True)
    base = rows[0]
    for row in rows:
        row["eligible"] = row["rough"]<=base["rough"] and row["change"]<=base["change"]
    (OUT/"screen.json").write_text(json.dumps(rows,indent=2,allow_nan=False))
    print(sorted([r for r in rows if r["eligible"]], key=lambda r:r["spp"])[:8])


if __name__ == "__main__":
    run()

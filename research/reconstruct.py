"""Temporal reconstruction for the fixed Cornell camera and translating spheres."""
import torch
from torch import nn

from cornell import ROOT, launch
from adaptive import dimensions

OUT = ROOT / "reconstruction_results"
SIZE = 768


def compile_kernels(training=False):
    files = ["classic.cu", "refine.cu", "cornell.cu", "cornell_view.cu",
             "adaptive.cu", "reconstruct.cu"]
    source = "#define BOX_COUNT 2\n" + "\n".join((ROOT / f).read_text() for f in files)
    names = ["plan_view"] if training else ["plan_view", "sample_view", "resolve_view"]
    return {k: torch.cuda._compile_kernel(source, k) for k in names}


class Plan:
    def __init__(self, scene, kernels, size=SIZE, training=False):
        self.scene, self.k, self.size = scene, kernels, size
        self.width, self.height = dimensions(size)
        self.blocks = (self.width*self.height+255)//256
        self.tags = torch.empty((self.height, self.width), device="cuda", dtype=torch.int32)
        self.old_tags = torch.zeros_like(self.tags)
        self.budget = torch.empty_like(self.tags)
        self.projected = torch.empty((*self.tags.shape, 4), device="cuda")
        self.prev = scene.balls.clone()
        self.training = training
        self.features = torch.empty_like(self.projected) if training else torch.empty(1, device="cuda")
        self.weights = torch.zeros(49, device="cuda") if training else torch.load(
            OUT / "sampling.pt", weights_only=True, map_location="cuda")

    def plan(self, fixed=0, boost=False, cache=None):
        extra = () if cache is None else (self.count, self.terms, cache, self.raw)
        launch(self.k["plan_view"], self.blocks, self.scene.scene, self.scene.balls,
               self.prev, self.weights, self.width, self.height, self.tags, self.budget, self.projected,
               self.features, int(self.training), fixed, self.old_tags, int(boost), *extra)


class Reconstruction(Plan):
    def __init__(self, scene, kernels, size=SIZE, *, fixed=0, spatial=True, temporal=True,
                 boost=True):
        super().__init__(scene, kernels, size)
        self.fixed, self.spatial, self.temporal = fixed, spatial, temporal
        self.boost = boost
        self.history = torch.zeros((*self.tags.shape, 3), device="cuda")
        self.raw = torch.empty_like(self.history)
        self.reuse = torch.empty_like(self.tags, dtype=torch.float32)
        self.light = scene.scene[2, 2].clone()
        self.phase = torch.zeros((), device="cuda", dtype=torch.int32)

    def reset(self):
        self.old_tags.zero_()
        self.phase.zero_()

    def sample(self, cache):
        s = self.scene
        launch(self.k["sample_view"], (self.width*self.height+7)//8, s.scene, s.balls, s.geom.lut,
               cache, self.raw, s.sequence, s.factor, self.width, self.height, self.tags, self.budget, self.phase)

    def __call__(self, size, spp, cache):
        assert size == self.size and spp == 256 and 0 <= self.fixed <= spp-32
        s = self.scene
        self.plan(self.fixed, self.boost, cache if hasattr(self, "terms") else None)
        self.sample(cache)
        result = torch.empty_like(self.history)
        launch(self.k["resolve_view"], self.blocks, self.raw, self.tags, self.projected,
               self.history, self.old_tags, result, self.width, self.height, int(self.spatial), int(self.temporal),
               s.scene, self.light, self.reuse)
        self.history.copy_(result)
        self.old_tags.copy_(self.tags)
        self.light.copy_(s.scene[2, 2])
        self.prev.copy_(s.balls)
        self.phase.add_(1)
        return result


def training_data():
    from adaptive import camera, compile_view
    from cornell import Cornell, display_rgb, network
    from moving_objects import make_lamp, lamp_position, pose, solve

    torch.manual_seed(411)
    OUT.mkdir(exist_ok=True)
    scene = Cornell(8, 1024)
    scene.setup()
    lamp = make_lamp(scene)
    model = network()
    draw = camera(scene, compile_view())
    plan = Plan(scene, compile_kernels(True), training=True)
    data = []
    with torch.no_grad():
        for frame in (0, 4, 8, 12, 16, 20):
            scene.balls.copy_(torch.tensor(pose(frame, "all"), device="cuda"))
            scene.scene[2, 2] = 2/9 + lamp_position(frame)/144
            scene.rebuild()
            e = lamp(lamp_position(frame))
            cache = list(solve(scene.transport, scene.rho, e, model, 16))[-1]/scene.rho
            plan.plan()
            rough = (plan.tags > 0) & (plan.tags != 3)
            def trace(seed, spp):
                scene.sequence = torch.quasirandom.SobolEngine(4, scramble=True, seed=seed).draw(spp).cuda()
                return display_rgb(draw(SIZE, spp, cache))[rough].float()
            reference = trace(6700+frame, 2048)
            error = torch.stack([(trace(6800+10*frame+j, 32)-reference).square().mean(1)
                                 for j in range(6)]).mean(0).sqrt()
            data.append(torch.cat([plan.features[rough], error[:, None]], dim=1))
    return torch.cat(data[:-1]), data[-1]


def train():
    import json
    train_set, valid = training_data()
    net = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 1)).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=.015)
    for step in range(1200):
        batch = train_set[torch.randint(len(train_set), (4096,), device="cuda")]
        prediction = net(batch[:, :4]).flatten()
        loss = torch.nn.functional.smooth_l1_loss(prediction, batch[:, 4], beta=3.)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    with torch.no_grad():
        predicted = net(valid[:, :4]).flatten()
        truth = valid[:, 4]
        metrics = dict(train=len(train_set), validation=len(valid),
                       validation_mae=(predicted-truth).abs().mean().item(),
                       constant_mae=(train_set[:, 4].median()-truth).abs().mean().item(),
                       score_quantiles=predicted.quantile(torch.tensor([.1,.25,.5,.75,.9],device="cuda")).tolist())
        print(metrics, flush=True)
        (OUT / "training.json").write_text(json.dumps(metrics, indent=2))
        torch.save(torch.cat([p.flatten() for p in net.parameters()]).cpu(), OUT / "sampling.pt")


if __name__ == "__main__":
    train()

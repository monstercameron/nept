"""Learn a warm-start rule on moving lamps in the original small training rooms."""
from pathlib import Path

import torch
from torch import nn

from solver import mean, rms

OUT = Path(__file__).resolve().parent / "model_results"


class MotionModel(nn.Module):
    """Predict extrapolation and global energy correction per color channel."""
    def __init__(self, width=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, 2))

    def forward(self, rho):
        avg = mean(rho)
        inputs = torch.stack([avg, rms(rho - avg)], -1)
        a, b = self.net(inputs).unbind(-1)
        return a.sigmoid(), b.tanh()


def update(transport, rho, emission, last, older, coefficients):
    prediction, correction, relaxation = coefficients
    guess = (last + prediction * (last - older)).clamp_min(0)
    gathered = rho * transport(emission + guess)
    corrected = gathered + correction * mean(gathered - guess)
    return torch.lerp(guess, corrected, relaxation).clamp_min(0)


def prepare(model, rho, relaxation=.8):
    # The room's diffuse materials are invariant under conductor motion.
    # Hoist the entire MLP and the spatial correction factor out of the frame.
    a, b = model(rho)
    return a, b * (rho / (1 - mean(rho))), relaxation


def load(width=8):
    model = MotionModel(width)
    model.load_state_dict(torch.load(OUT / f"motion_{width}.pt", map_location="cpu",
                                     weights_only=True))
    return model.cuda().eval()


def train():
    from experiment import dataset
    from solver import reference

    OUT.mkdir(exist_ok=True)
    torch.manual_seed(123)
    (f, rho, direct), _, _ = dataset(6, 32, 1024, 123, "cuda")
    # Move between two different emitter footprints in each fixed room.
    # The training rooms share a ceiling layout even when the box moves.
    from rooms import Room
    second = torch.stack([Room(6, 123+i, "cuda").material(6123+i)[1] for i in range(32)])
    direct2 = rho * torch.bmm(f, second)
    first = reference(f, rho, direct)
    last = reference(f, rho, direct2)
    # Linearity gives exact intermediate targets including a stop and reversal.
    phases = torch.tensor([0, .08, .16, .24, .32, .4, .4, .32, .24, .16, .08, 0],
                          device="cuda")
    targets = torch.lerp(first, last, phases[:, None, None, None])
    lights = torch.lerp(direct, direct2, phases[:, None, None, None])
    for width in (8, 24):
        torch.manual_seed(123)
        model = MotionModel(width).cuda()
        opt = torch.optim.Adam(model.parameters(), lr=.025)
        for i in range(160):
            opt.zero_grad(set_to_none=True)
            a, correction, _ = prepare(model, rho)
            x = older = first
            loss = 0.
            for light, target in zip(lights[1:], targets[1:]):
                guess = (x + a * (x - older)).clamp_min(0)
                y = light + rho * torch.bmm(f, guess)
                older, x = x, (y + correction * mean(y - guess)).clamp_min(0)
                loss = loss + (rms(x - target) / rms(target)).mean()
            loss = loss / (len(phases) - 1)
            loss.backward()
            opt.step()
            if i in (0, 79, 159):
                print(width, i, float(loss.detach()), flush=True)
        torch.save(model.state_dict(), OUT / f"motion_{width}.pt")


if __name__ == "__main__":
    train()

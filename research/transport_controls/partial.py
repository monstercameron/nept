"""How much scope is there for learned scheduling of diffuse light transport?

Requires the patch_solver random-room cache for the experiment. Tests use only
synthetic tensors. CPU diagnostic only, with no timed code or GPU dependencies.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch


MODES = ("cold", "reuse", "extrapolate")
ROOT = Path(__file__).resolve().parent


def pool(field):
    """Average over the four patches in each cell."""
    return field.unflatten(0, (-1, 4)).mean(1)


def lift(field):
    return field.repeat_interleave(4, 0)


def cell_energy(field):
    """Per cell, per state, sum squared RGB magnitude across subpatches."""
    return field.reshape(-1, 4, field.shape[-1] // 3, 3).square().sum((1, 3))


def magnitude(field):
    return cell_energy(field).sum(0).sqrt()


def select(score, fraction):
    count = max(1, round(len(score) * fraction))
    best = score.topk(count, dim=0).indices
    chosen = torch.zeros_like(score).scatter_(0, best, 1)
    return lift(chosen).repeat_interleave(3, 1)


def converge(f, rho, start, initial):
    """Solve change = start + rho * F @ change on the same fixed rays."""
    x = initial
    tolerance = max(1e-12, 8 * torch.finfo(f.dtype).eps)
    for _ in range(200):
        y = start + rho * (f @ x)
        if (magnitude(y - x) <= tolerance * magnitude(y).clamp_min(1e-20)).all():
            return y
        x = y
    raise ValueError("Reference did not converge for every state")


@torch.no_grad()
def evaluate(f, rho, r, fractions=(.125, .25)):
    # Fields contain multiple independent RGB states stacked in columns.
    cells = f.shape[0] // 4
    cases = r.shape[1] // 3
    if not torch.equal(rho, lift(pool(rho))):
        raise ValueError("Reflectance must be constant inside each cell")
    if rho.min() <= 0 or rho.max() >= 1:
        raise ValueError("Expected 0 < reflectance < 1")
    if f.min() < 0 or (f.sum(1) - 1).abs().max() > 2e-5:
        raise ValueError("Expected nonnegative, row-normalized transport")
    # H = F P, D = M F, where P lifts and M averages. Neither assumes symmetry.
    blocks = f.reshape(len(f), cells, 4)
    h, dual = blocks.sum(2), pool(f)
    system = torch.eye(cells, dtype=f.dtype) - pool(rho).T[:, :, None] * pool(h)
    rho = rho.repeat(1, cases)

    def solve(coarse_rhs):
        rhs = coarse_rhs.reshape(cells, cases, 3).permute(2, 0, 1)
        sol = torch.linalg.solve(system, rhs)
        return sol.permute(1, 2, 0).reshape(cells, -1)

    coarse = solve(pool(r))
    detail = r - lift(coarse) + rho * (h @ coarse)
    torch.testing.assert_close(pool(detail), torch.zeros_like(coarse),
                               atol=1e-4 * float(r.abs().max()), rtol=0)
    base = lift(coarse) + detail
    low = pool(rho) * (dual @ detail)
    second = base + lift(solve(low))

    # For zero-mean detail, only variation of row weights inside a source
    # cell matters. Approximate its covariance by an isotropic variance.
    moment = (blocks.square().sum(2) - .25 * h.square()).clamp_min(0)
    score = (rho * (moment @ pool(detail.square()))).reshape(cells, 4, cases, 3).sum((1, 3))
    local = cell_energy(detail / rho.sqrt())

    # Only the reference, oracle rankings and scoring see these dense results.
    # Masking the full result reproduces evaluating just selected receiving rows.
    exact = rho * (f @ detail)
    torch.testing.assert_close(low, pool(exact), atol=1e-5 * float(exact.abs().max()), rtol=0)
    fine = exact - lift(low)
    truth = converge(f, rho, r, base)
    scale = magnitude(truth).clamp_min(1e-20)

    def error(estimate):
        return 100 * magnitude(truth - estimate) / scale

    results = {"base": error(base), "means": error(second), "full": error(second + fine)}
    ranks = {
        "local": local,
        "variance": score,
        "detail_oracle": cell_energy(fine),
        # Exact best choice at fixed count for this particular pair of updates.
        "error_oracle": cell_energy(truth - second) - cell_energy(truth - second - fine),
    }
    for fraction in fractions:
        for label, rank in ranks.items():
            mask = select(rank, fraction)
            results[f"{label}_{fraction:g}"] = error(second + mask * fine)
    return results

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="patch_solver/cache/rooms_2 directory")
    parser.add_argument("--output", type=Path, default=ROOT / "validation.json")
    args = parser.parse_args()
    torch.set_num_threads(3)
    rows = []
    with torch.serialization.safe_globals([SimpleNamespace]):
        for seed in range(900000, 900032):
            room = torch.load(args.cache / f"{seed}.pt", map_location="cpu", weights_only=True)
            if room["r"].shape[1] != 18:
                raise ValueError("Expected two sequences of three RGB starting states")
            rows.append(evaluate(room["f"], room["rho"], room["r"]))

    summary = {}
    for name in rows[0]:
        err = torch.stack([row[name] for row in rows]).reshape(-1, len(MODES))
        summary[name] = {
            mode: {"mean": round(column.mean().item(), 6),
                   "p90": round(column.quantile(.9).item(), 6)}
            for mode, column in zip(MODES, err.T)
        }
        print(f"{name:25}", *[f"{x:.4f}" for x in err.mean(0)])
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()

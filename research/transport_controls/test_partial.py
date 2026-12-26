"""Small, deterministic checks independent of the training cache."""
import unittest

import torch

from partial import converge, evaluate, lift, pool, select


class Checks(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(803)

        def draw(*dims):
            return torch.rand(*dims, dtype=torch.float64, generator=rng)

        f = draw(32, 32)
        self.f = f / f.sum(1, keepdim=True)
        self.rho = lift(.1 + .7 * draw(8, 3))
        self.r = draw(32, 6) - .5

    def test_reference_against_dense_solve(self):
        rho = self.rho.repeat(1, 2)
        truth = converge(self.f, rho, self.r, torch.zeros_like(self.r))
        systems = torch.eye(32) - rho.T[:, :, None] * self.f
        direct = torch.linalg.solve(systems, self.r.T.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(truth.T, direct, atol=1e-6, rtol=1e-6)

    def test_oracle_and_full_budget(self):
        scores = evaluate(self.f, self.rho, self.r, (.25, 1.))
        for method in ("local", "variance", "detail_oracle", "error_oracle"):
            self.assertTrue((scores["error_oracle_0.25"] <= scores[method+"_0.25"] + 1e-9).all())
            torch.testing.assert_close(scores[method+"_1"], scores["full"])

    def test_budget_is_shared_over_rgb(self):
        selected = select(torch.tensor([[1., 3.], [2., 0.]]), .5)
        expected = torch.tensor([[0., 0., 0., 1., 1., 1.], [1., 1., 1., 0., 0., 0.]])
        torch.testing.assert_close(selected, lift(expected))

    def test_cell_constant_transport_needs_no_detail(self):
        f = lift(pool(self.f))
        scores = evaluate(f, self.rho, self.r)
        torch.testing.assert_close(scores["means"], scores["full"])
        self.assertLess(scores["full"].max().item(), 1e-8)

    def test_invalid_inputs(self):
        self.rho[0] *= .9
        with self.assertRaises(ValueError):
            evaluate(self.f, self.rho, self.r)


if __name__ == "__main__":
    unittest.main()

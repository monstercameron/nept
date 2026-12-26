import unittest

import torch

from motion_model import MotionModel, prepare, update
from moving_objects import N, pose


class MotionModelTests(unittest.TestCase):
    def test_fixed_point(self):
        rho = torch.full((1, 10, 3), .5)
        x = torch.ones_like(rho)
        model = MotionModel(8)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 42)
        coeff = prepare(model, rho)
        torch.testing.assert_close(update(lambda y: y, rho, x, x, x, coeff), x)

    def test_substeps(self):
        for i in range(N):
            self.assertEqual(pose(i, "all"), pose(i * 8 / 8, "all"))
            for j in range(1, 8):
                pose(i + j / 8, "all")  # also checks contact and intersections

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_adaptive_camera(self):
        from adaptive import camera, compile_view
        from cornell import Cornell, display_rgb
        scene = Cornell(2, 64)
        scene.setup()
        view = camera(scene, compile_view(), 32)
        for i in (0, 23.125, 77.75, 139):
            scene.balls.copy_(torch.tensor(pose(i, "all"), device="cuda"))
            uniform = scene.render(97, 32, scene.rho)
            warp = view(97, 32, scene.rho)
            error = (display_rgb(uniform).int() - display_rgb(warp).int()).abs()
            self.assertLessEqual(error.max().item(), 1)
            adaptive = view(97, 256, scene.rho)
            self.assertTrue(torch.isfinite(adaptive).all())
            self.assertGreaterEqual(adaptive.min().item(), 0)
            self.assertLessEqual(adaptive.max().item(), 11.00001)


if __name__ == "__main__":
    unittest.main()

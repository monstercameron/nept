import unittest

import torch
from cornell import Cornell, display_rgb
from moving_objects import pose, lamp_position
from reconstruct import Reconstruction, compile_kernels
from shape_runtime import SELECTED, ShapeCamera, score_source
from shape_screen import predictor
from shape_train import SHAPES


class ShapeTests(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(len(set(SHAPES)), 46)
        for invalid in ("2_1","4_80_1","4_4_2"):
            with self.assertRaises(ValueError):
                score_source(invalid,1.)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    @torch.no_grad()
    def test_packed_scores_and_cached_camera(self):
        scene = Cornell(8,128)
        scene.setup()
        size = 385
        chosen = SELECTED
        cached = ShapeCamera(scene,chosen,size=size)
        normal = Reconstruction(scene, compile_kernels(), size)
        cached.training = True
        cached.features = torch.empty_like(cached.projected)
        net = predictor(chosen, cached.weights)
        for t in (1, 24, 71.5, 111, 144):
            scene.balls.copy_(torch.tensor(pose(t,"all"), device="cuda"))
            scene.scene[2,2] = 2/9 + lamp_position(t)/144
            # Change spatial lighting independently of the fixed intersection weights.
            cache = torch.rand_like(scene.rho)
            a = cached(size,256,cache)
            b = normal(size,256,cache)
            self.assertTrue(torch.equal(cached.tags,normal.tags))
            rough = (cached.tags>0)&(cached.tags!=3)
            expected = net(cached.features[rough])
            torch.testing.assert_close(cached.projected[...,3][rough],expected,atol=1e-4,rtol=1e-5)
            flat = cached.budget==0
            self.assertGreater(flat.sum().item(), size*size*.5)
            self.assertTrue((cached.tags[flat]==0).all())
            torch.testing.assert_close(a[flat], b[flat], rtol=1e-4, atol=1e-5)
            error = (display_rgb(a[flat]).int()-display_rgb(b[flat]).int()).abs()
            self.assertLessEqual(error.max().item(),1)

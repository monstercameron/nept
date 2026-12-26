import unittest
import torch
from cornell import Cornell, check_geometry


class MaterialTests(unittest.TestCase):
    def test_no_interpenetration(self):
        check_geometry()

    @unittest.skipUnless(torch.cuda.is_available() and hasattr(torch.cuda,"_compile_kernel"),
                         "CUDA with NVRTC required")
    def test_transport_and_parallel_camera_rays(self):
        s=Cornell(16,32)
        s.setup()
        self.assertGreaterEqual(s.hits.min().item(),0)
        self.assertLess(s.hits.max().item(),s.p)
        reflected=s.transport(torch.ones_like(s.rho))
        self.assertGreaterEqual(reflected.min().item(),0.)
        self.assertLessEqual(reflected.max().item(),1.00001)
        self.assertTrue((reflected[...,0]!=reflected[...,2]).any())
        self.assertEqual((s.e[0,:,0]>0).sum().item(),12*16*16)
        # This sampling pattern includes a direction with exactly zero x.
        # Unit-bounded input cannot return more than emission plus one.
        image=s.render(768,128,s.rho)
        self.assertTrue(torch.isfinite(image).all())
        self.assertGreaterEqual(image.min().item(),0)
        self.assertLessEqual(image.max().item(),11.00001)


if __name__=="__main__":
    unittest.main()

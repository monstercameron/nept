import unittest
import torch

from orbital import Bay,flight
from ray_predict import RayCamera,network,OUT


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class RayTests(unittest.TestCase):
    @torch.no_grad()
    def test_protected_mirror_and_matched_budget(self):
        s = Bay(8,128)
        s.setup()
        size = (512,288)
        cams = [RayCamera(s,"guard",protect=True,size=size),
                RayCamera(s,"guard",False,size=size),
                RayCamera(s,"guard",local=True,size=size)]
        for t in (0,.5,1,72):
            s.balls.copy_(torch.tensor(flight(t),device="cuda"))
            images = [cam(size,256,s.rho) for cam in cams]
            mirror = cams[0].tags==3
            self.assertTrue(mirror.any())
            self.assertTrue((cams[0].budget[mirror]==32).all())
            self.assertTrue(torch.equal(images[0][mirror],cams[0].raw[mirror]))
            for cam,image in zip(cams,images):
                self.assertTrue(torch.equal(cam.budget,cams[0].budget))
                self.assertTrue(torch.isfinite(image).all())

    @torch.no_grad()
    def test_sparse_reconstruction(self):
        s = Bay(8,128)
        s.setup()
        size = (512,288)
        model = network().cuda()
        model.load_state_dict(torch.load(OUT/"weights.pt",weights_only=True))
        cam = RayCamera(s,"quarter",record=True,size=size)
        for mode in (0,1,2,3):
            cam.mode = mode
            cam.reset()
            for t in (0,.25,.5,72):
                s.balls.copy_(torch.tensor(flight(t),device="cuda"))
                # Any read of skipped or uninitialized color would propagate a NaN.
                cam.raw.fill_(float("nan"))
                output = cam(size,256,s.rho)
                self.assertTrue(torch.isfinite(output).all())
                self.assertTrue((output>=0).all())
                self.assertTrue((cam.budget[cam.tags<0]==96).all())
                mirror = cam.tags==3
                metal = cam.tags>0
                skipped = cam.budget==0
                self.assertEqual(bool((mirror & skipped).any()),mode==2)
                self.assertEqual(bool((metal & ~mirror & skipped).any()),mode!=0)
                rows = cam.records[metal]
                self.assertTrue(torch.isfinite(rows).all())
                self.assertTrue((rows[:,10:12]>0).all())
                if t==0:
                    self.assertTrue((rows[:,4]==0).all())
                self.assertTrue((cam.records[mirror][:,4]==0).all())
                expected = (model(rows[:,:12])[:,:,None]*rows[:,12:].reshape(-1,4,3)).sum(1)
                torch.testing.assert_close(output[metal],expected,rtol=2e-5,atol=2e-6)
                self.assertTrue(torch.equal(output[~metal],cam.raw[~metal]))


if __name__=="__main__":
    unittest.main()

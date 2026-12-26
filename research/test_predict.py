import unittest
import torch

from moving_objects import pose, lamp_position, make_lamp
from cornell import Cornell
from orbital import Bay, flight
from orbital_bench import reference
from predict_train import TEN,features,make_net,stencil
from predict_data import OUT,proximity
from predict_solver import Predictor
from selective import PathIndex,compile_index


@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class PredictTests(unittest.TestCase):
    @torch.no_grad()
    def test_refresh_and_inference(self):
        net = make_net().cuda()
        for bay,period in [(True,4),(False,2),(True,10)]:
            folder = TEN if period==10 else OUT
            net.load_state_dict(torch.load(folder/"predict.pt",weights_only=True))
            s = Bay() if bay else Cornell(8,1024)
            s.setup()
            lamp = s.lamp() if bay else make_lamp(s)
            idx = s.index() if bay else PathIndex(s,compile_index(),[0,1,2,3])
            last = reference(s,s.e)
            pred = Predictor(s,idx,last,period,"neural")
            phases,lookup = stencil(s.p,period)
            schedule = pred.schedule.long()
            valid = schedule[schedule>=0]
            self.assertTrue(torch.equal(valid.sort().values,torch.arange(s.p,device="cuda")))
            if period==10:
                self.assertEqual(set((schedule>=0).sum(1).tolist()),{3673,3674})
                self.assertTrue((lookup//64==torch.arange(s.p,device="cuda")[None,:,None]//64).all())
            for k in range(period):
                self.assertTrue((phases[schedule[k][schedule[k]>=0]]==k).all())
                self.assertTrue((phases[lookup[k,phases!=k]]==k).all())
            for i in range(1,period+4):
                k = (i-1)%period
                s.balls.copy_(torch.tensor((flight if bay else pose)(i*2.5,"all"),device="cuda"))
                pos = torch.tensor(lamp_position(i/2),device="cuda")
                e = lamp(pos)
                old,speed = pred.lamp.clone(),pred.lamp_speed.clone()
                pred.refresh()
                measured = phases==k
                out = pred.correct(e,pos,last)
                self.assertTrue(torch.isfinite(out).all() and out.min()>=0)
                # Rebuild into independent storage for a full-traversal comparison.
                cache = s.hits,s.weights
                s.hits,s.weights = torch.empty_like(s.hits),torch.empty_like(s.weights)
                s.rebuild()
                for partial,full in zip(cache,(s.hits,s.weights)):
                    self.assertTrue(torch.equal(partial[measured],full[measured]))
                actual = s.rho*s.transport(e+last)
                torch.testing.assert_close(out[:,measured],actual[:,measured],rtol=2e-6,atol=2e-6)
                s.hits,s.weights = cache
                age = ((k-phases)%period)[:,None]
                base,own = pred.base[0],pred.slope[0]
                samples = own[lookup[k]]
                near = samples.mean(1)
                spread = (samples-near[:,None]).abs().mean(1)
                turn = 16*(pos-old[phases])[:,None]*speed[phases,None]/age.clamp_min(1)
                scale = 100/(base+.1)
                dist = proximity(pred.pos,s.balls)[:,None].expand_as(base)
                x = features(own*scale,near*scale,spread*scale,base,s.rho[0],dist,
                             age.expand_as(base),turn.expand_as(base),period)
                a,b = net(x).unbind(-1)
                expected = (base+age*(a*own+b*near)).clamp_min(0)*s.rho[0]
                torch.testing.assert_close(out[0],expected,rtol=2e-5,atol=2e-6)
                last = out


if __name__=="__main__":
    unittest.main()

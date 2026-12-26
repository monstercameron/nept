import unittest

import torch

from solver import NePT, iterate, reference
from temporal import predict, solve


class TemporalChecks(unittest.TestCase):
    def setUp(self):
        self.f = torch.tensor([[[0.,.7,.3],[.25,0.,.75],[.4,.6,0.]]])
        self.rho = torch.tensor([[[.6,.7,.8],[.4,.5,.6],[.6,.7,.5]]])
        self.e = torch.tensor([[[1.,2.,3.],[0.,0.,0.],[0.,0.,0.]]])
        self.direct = self.rho*(self.f@self.e)

    def test_fused_update(self):
        model = NePT()
        for guess in (None,self.direct):
            a = list(iterate(self.f,self.rho,self.direct,model,5,initial=guess))
            b = list(solve(lambda x:self.f@x,self.rho,self.e,model,5,guess))
            for x,y in zip(a,b):
                torch.testing.assert_close(x,y)

    def test_fixed_point_remains_still(self):
        solution = reference(self.f,self.rho,self.direct)
        y = next(iterate(self.f,self.rho,self.direct,"uniform",1,initial=solution))
        torch.testing.assert_close(y,solution)

    def test_reference_interpolation(self):
        other=self.rho*(self.f@self.e.flip(1))
        blended=reference(self.f,self.rho,torch.lerp(self.direct,other,.25))
        a=reference(self.f,self.rho,self.direct)
        b=reference(self.f,self.rho,other)
        torch.testing.assert_close(blended,torch.lerp(a,b,.25))

    def test_reset_and_nonnegative_prediction(self):
        self.assertIsNone(predict(None,self.e,"predict"))
        self.assertIsNone(predict(self.direct,None,"cold"))
        self.assertIs(predict(self.direct,None,"predict"),self.direct)
        self.assertIs(predict(self.direct,self.e,"reuse"),self.direct)
        y=predict(self.direct,self.e,"predict")
        self.assertTrue((y>=0).all())
        torch.testing.assert_close(y,torch.relu(2*self.direct-self.e))

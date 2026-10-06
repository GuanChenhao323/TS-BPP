"""Local derivative checks for the diagnostic, not real-model attribution."""
import unittest
import torch
from diagnose_epoch1_effect_gradient import analytic_effect_gradient, state_equal


class DiagnosticMathTest(unittest.TestCase):
    def test_recursive_model_extra_state_is_compared(self):
        left = {'weight':torch.tensor([1.]), '_extra_state':{'names':['a'], 'count':2, 'empty':None}}
        right = {'weight':torch.tensor([1.]), '_extra_state':{'names':['a'], 'count':2, 'empty':None}}
        self.assertTrue(state_equal(left, right))
        right['_extra_state']['count'] = 3
        self.assertFalse(state_equal(left, right))
        right['_extra_state']['count'] = 2
        right['weight'] = torch.tensor([2.])
        self.assertFalse(state_equal(left, right))

    def test_real_weighted_bce_gradient_and_small_scale(self):
        for scale in (1., 1e-3, 1e-12):
            z = torch.tensor([[2., -1., .3], [-.7, 1.5, 5.]], requires_grad=True)
            y = torch.tensor([[.1,.8,.4],[.2,.9,.7]])
            w = torch.tensor([[.5,.3,0.],[.2,.4,.9]])*scale
            valid = torch.tensor([[True,True,True],[True,False,True]])
            active = valid & (w>0)
            loss = (.1*torch.nn.functional.binary_cross_entropy_with_logits(z[active],y[active],reduction='none')*w[active]).sum()/w[active].sum().clamp_min(1e-8)
            actual = torch.autograd.grad(loss,z)[0]
            expected = analytic_effect_gradient(z,y,w,valid,.1)
            torch.testing.assert_close(actual,expected)
            self.assertLessEqual(float(actual.abs().sum()),.1+1e-6)

    def test_unknown_rows_have_no_derivative(self):
        z = torch.tensor([[float('nan'), 2.]])
        y = torch.tensor([[float('nan'), .8]])
        w = torch.zeros(1,2)
        derivative = analytic_effect_gradient(z,y,w,torch.zeros(1,2,dtype=torch.bool),.1)
        self.assertTrue(torch.equal(derivative,torch.zeros_like(derivative)))


if __name__ == '__main__':
    unittest.main()

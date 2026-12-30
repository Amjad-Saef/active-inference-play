import unittest
import torch
from pilot import scores,kl

class TestPilot(unittest.TestCase):
    def test_noise(self):
        p=torch.tensor([[[.5,.5],[1.,0.]],[[.5,.5],[0.,1.]]])
        g,h=scores(p)
        self.assertEqual(g[0].item(),0.)
        self.assertGreater(g[1].item(),.69)
        self.assertEqual(h[0],h[1])
    def test_prior(self):
        z=torch.zeros(8)
        self.assertEqual(kl(z,z,z,z).item(),0.)
        self.assertAlmostEqual(kl(z+1,z,z,z).item(),4.)

import unittest
import numpy as np
from scipy.special import expit
from decisions import macro


class BoundTests(unittest.TestCase):
    def test_log_odds_bound(self):
        rng = np.random.default_rng(7)
        a,b,c,d = rng.random((4,50000))
        x,z = rng.uniform(-7,7,(2,len(a)))
        p,q=expit(x),expit(z)
        diff=macro(a,b,p)-macro(a,b,q)
        self.assertTrue((abs(diff)<=abs(x-z)/8+1e-10).all())
        self.assertTrue((abs(diff-macro(c,d,p)+macro(c,d,q))<=abs(x-z)/4+1e-10).all())
        # At t=1 and odds=f/2 the derivative of the positive-class term reaches 1/8.
        v=np.log(.1/2)
        diff=macro(1,.1,expit(v+1e-5))-macro(1,.1,expit(v-1e-5))
        self.assertAlmostEqual(diff/2e-5,1/8,places=8)

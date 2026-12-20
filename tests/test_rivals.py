"""The grid can propose a cutoff. The rival proof checks it continuously."""
import unittest
import numpy as np
from rival_check import check

class RivalBoundsTest(unittest.TestCase):
    def test_interior_peak(self):
        y=np.r_[np.ones(100),np.zeros(100)]
        s=np.repeat([.8,.6,.8,.6,.1],[71,29,6,13,81])
        proof=check(y,s,(.8+.6)/2,.01,.50)
        self.assertGreater(proof['margin'],0)
        self.assertLess(proof['selected_upper'],proof['rival_lower'])
        self.assertLessEqual(proof['selected_lower'],.081481)
        self.assertGreater(proof['rival_lower'],.107)
        self.assertIsNone(check(y,s,(.6+.1)/2,.01,.50))
    def test_tied_minimizers(self):
        y=np.array([1,0])
        self.assertIsNone(check(y,np.array([.5,.5]),1,.2,.8))

from fractions import Fraction as F
import unittest
import numpy as np
from certified import solve,curves,count_menu,certify,endpoint
from decisions import macro,rates,partitions
from interval import grid
from pilot import bounds

class CertificateTests(unittest.TestCase):
    def test_counterexample(self):
        y=np.r_[np.ones(100),np.zeros(100)]
        q=np.repeat([.8,.6,.8,.6,.1],[71,29,6,13,81])
        cut,status,b,initial=solve(y,q,.01,.5)
        self.assertEqual(status,'grid')
        self.assertEqual(rates(y,q,cut),(.71,.06))
        self.assertEqual(rates(y,q,initial),(1.,.19))
        self.assertGreater(macro(.71,.06,.036)-macro(1.,.19,.036),.107)
        cuts,counts=count_menu(y,q)
        self.assertTrue(certify(counts,2,F(82,1000),F(1,100),F(1,2),3))
        self.assertLess(float(b),.082)
    def test_rational_transform(self):
        lo,hi=F(1,13),F(7,9)
        counts=[(7,11),(6,4),(1,0),(0,0)]
        for (tp,fp),(n,d) in zip(counts,curves(counts,lo,hi)):
            for z in (0,1,7,15):
                p=(lo+hi*z)/(1+z)
                t,f=F(tp,7),F(fp,11)
                val=F(sum(v*z**i for i,v in enumerate(n)),sum(v*z**i for i,v in enumerate(d)))
                self.assertEqual(val,macro(t,f,p))
    def test_certified_losses(self):
        rng=np.random.default_rng(537)
        for i in range(80):
            y=np.r_[np.ones(9),np.zeros(47)]
            q=np.round(rng.uniform(size=len(y)),2)
            lo,hi=sorted(rng.uniform(.001,.999,size=2))
            cut,status,b,initial=solve(y,q,lo,hi)
            c,t,f=partitions(y,q)
            score=macro(t,f,grid(1024,lo,hi))
            gap=(score.max(1,keepdims=True)-score).max(0)
            self.assertGreaterEqual(gap.min()+1e-12,float(b))
            if status!='grid':
                self.assertAlmostEqual(gap[c==cut][0],float(b))
    def test_boundary_inputs(self):
        self.assertEqual(bounds(0)[0],.001)
        self.assertEqual(bounds(100)[1],.999)
        for y,q in [([1,1],[0,1]),([0,1],[0,2]),([0,1],[0,np.nan])]:
            with self.assertRaises(ValueError):solve(y,q)

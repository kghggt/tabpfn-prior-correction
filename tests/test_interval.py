import unittest
import numpy as np
from interval import decide_interval, assess, grid, boundary
from decisions import macro, partitions, rates

class IntervalTests(unittest.TestCase):
    def test_crossings_and_floor(self):
        # Every ordered empirical ROC pair with 0..6 successes per class.
        a=np.arange(7)/6
        t,f,u,v=np.meshgrid(a,a,a,a)
        i=(t>=u)&(f>=v)&((t>u)|(f>v))
        p=grid(400,.0001,.9999)
        low=macro(t[i],f[i],p)
        high=macro(u[i],v[i],p)
        assert not ((np.maximum.accumulate(low-high,axis=0)>1e-10)&(low<high-1e-10)).any()
        np.testing.assert_allclose(low.min(axis=0),np.minimum(low[0],low[-1]),atol=1e-12)
        self.assertEqual(boundary(.4,.01,.4,.01)[0],'tie')
        tag,root=boundary(1.,1.,0.,0.,.01,.99)
        self.assertEqual(tag,'cross')
        self.assertAlmostEqual(root,.5)
    def test_tie_derivative_identity(self):
        p,t,f=np.random.default_rng(3).uniform(.001,.999,size=(3,10000))
        s=p*(1+t)+(1-p)*f
        h=1-macro(t,f,p)
        def d(z):
            return (1-2*h)*((1-p)/(2-z)-p/z)/2+h*(1-2*p)/2+h*h*(z-1)
        true=p*t*(1-p)*f/s**2-(1-p)*(1-f)*p*(1-t)/(2-s)**2
        np.testing.assert_allclose(d(s),true,atol=1e-12)
    def test_objectives(self):
        rng=np.random.default_rng(6)
        y=np.r_[np.ones(10),np.zeros(190)]
        q=np.round(rng.random(200),2)
        cuts=decide_interval(y,q)
        d=assess(cuts,y,q,k=256)
        levels,t,f=partitions(y,q)
        for c,a,b in zip(levels,t,f):
            np.testing.assert_allclose(rates(y,q,c),(a,b),atol=1e-12)
        z=macro(t,f,grid(256))
        self.assertAlmostEqual(d['floor_W'],z.min(axis=0).max())
        self.assertAlmostEqual(d['loss_R'],(z.max(axis=1)[:,None]-z).max(axis=0).min())
        dense=assess(cuts,y,q,k=4096)
        self.assertLessEqual(dense['loss_R']-d['loss_R'],np.log(19)/(8*256)+1e-12)

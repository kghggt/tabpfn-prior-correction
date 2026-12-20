"""Decisions with a stated range or an aggregate prevalence pilot."""
import numpy as np
from scipy.stats import beta
from decisions import macro, best, partitions
from interval import choose, grid
from certified import solve

def bounds(x,n=100):
    if not 0<=x<=n or n<1: raise ValueError('invalid count')
    lo=beta.ppf(.025,x,n-x+1) if x else 0.
    hi=beta.ppf(.975,x+1,n-x) if x<n else 1.
    return max(.001,lo),min(.999,hi)

def prior_rules(y,oof,x,n=100):
    lo,hi=bounds(x,n)
    r,status,_,_=solve(y,oof,lo,hi)
    pt=best(partitions(y,oof),(x+.5)/(n+1))
    return {'Point':pt,'Pilot':r},status,lo,hi

def averages(y,oof,lo=.05,hi=.5):
    c,t,f=partitions(y,oof)
    # Trapezoidal integral in prevalence or in log odds.
    def avg(p):
        z=macro(t,f,p)
        return choose(c,(z[:-1]+z[1:]).mean(axis=0)/2)
    return {'LinAvg':avg(np.linspace(lo,hi,257)[:,None]),'LogAvg':avg(grid(256,lo,hi))}

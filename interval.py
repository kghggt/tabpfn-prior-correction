"""Validation-only interval decisions and separate held-out diagnostics."""
import numpy as np
from scipy.special import expit, logit
from decisions import macro, rates, partitions, best

LO, HI = .05, .50
POLICIES = ('D','U','V','J','G','A','W','R')
COMPARATORS = ('U','V','J','G','A','W')
def grid(k,lo=LO,hi=HI):
    if k<1 or not 0<lo<hi<1: raise ValueError('invalid grid')
    return expit(np.linspace(logit(lo),logit(hi),k+1))[:,None]

def choose(cuts,value):
    tied=np.flatnonzero(value>=value.max()-1e-12)
    return cuts[tied[np.argmin(np.abs(cuts[tied]-.5))]]

def decide_interval(y,oof,lo=LO,hi=HI,k=256):
    cuts,t,f=table=partitions(y,oof)
    p=grid(k,lo,hi)
    scores=macro(t,f,p)
    worst=(scores.max(axis=1,keepdims=True)-scores).max(axis=0)
    return dict(D=.5,U=y.mean(),V=best(table,y.mean()),J=best(table,None),
                G=best(table,expit((logit(lo)+logit(hi))/2)),
                A=best(table,(lo+hi)/2),
                W=choose(cuts,np.minimum(scores[0],scores[-1])),
                R=choose(cuts,-worst))

def assess(cuts,truth,query,lo=LO,hi=HI,k=512):
    # The evaluation envelope is the empirical maximum over *all* test
    # score partitions. It is never exposed to the policy above.
    _,t,f=partitions(truth,query)
    p=grid(k,lo,hi)
    envelope=macro(t,f,p).max(axis=1)
    out={}
    for key,c in cuts.items():
        a,b=rates(truth,query,c)
        curve=macro(a,b,p[:,0])
        out.update({'cut_'+key:c,'t_'+key:a,'f_'+key:b,
                    'loss_'+key:(envelope-curve).max(),
                    'floor_'+key:min(curve[0],curve[-1]),
                    'observed_'+key:macro(a,b,truth.mean())})
    return out

def boundary(t1,f1,t0,f0,lo=LO,hi=HI):
    """Lower cut listed first. Only return a root for a strict interior crossing."""
    if t1<t0 or f1<f0: raise ValueError('rates are not ordered')
    if (t1,f1)==(t0,f0): return 'tie',np.nan
    def gap(p): return macro(t1,f1,p)-macro(t0,f0,p)
    if gap(lo)>=0: return 'lower',np.nan
    if gap(hi)<=0: return 'higher',np.nan
    for _ in range(44):
        mid=(lo+hi)/2
        if gap(mid)<0: lo=mid
        else: hi=mid
    return 'cross',(lo+hi)/2

"""All six prespecified comparisons. Sources, not seeds, are the resampling units."""
import numpy as np
import pandas as pd

LABELS = ('U-D, 5%', 'U-V, 5%', 'U-V, natural', 'interaction, neural',
          'interaction, neural minus conventional', 'T-V, 5%')


def holm(p):
    p = np.array(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def contrasts(data):
    d = data[(data.panel=='external') & data.paired].copy()
    d['family'] = np.where(d.model.isin(['pfn','icl']),'N','C')
    g = d.groupby(['source','id','arm','family'])[
        ['default','uniform','oof','transport']].mean()
    g = g.groupby(level=['source','arm','family']).mean().unstack(['arm','family'])
    def diff(rule, base, arm='five', family='N'):
        return g[rule,arm,family]-g[base,arm,family]
    a = diff('uniform','oof')
    b = diff('uniform','oof','natural')
    conv = diff('uniform','oof','five','C')-diff('uniform','oof','natural','C')
    return pd.DataFrame(dict(zip(LABELS,[diff('uniform','default'),a,b,a-b,a-b-conv,
                                          diff('transport','oof')])))


def tests(c):
    rng = np.random.default_rng(20261220)
    x = c.to_numpy()
    n = len(x)
    if n==0 or not np.isfinite(x).all():
        raise ValueError('invalid source matrix')
    mu = x.mean(axis=0)
    extreme = np.zeros(x.shape[1])
    for _ in range(100):
        signs = rng.choice([-1.,1.],size=(1000,n))
        extreme += (abs(signs@x/n)>=abs(mu)-1e-14).sum(axis=0)
    p = (extreme+1)/100001
    boot = rng.integers(n,size=(10000,n))
    lo,hi = np.quantile(x[boot].mean(axis=1),[.025,.975],axis=0)
    return pd.DataFrame(dict(contrast=c.columns, sources=n, delta=mu, low=lo, high=hi,
                             wins=(x>1e-12).sum(axis=0), losses=(x< -1e-12).sum(axis=0),
                             p=p, holm=holm(p)))

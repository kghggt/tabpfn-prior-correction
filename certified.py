"""Minimax binary macro-F1. Exact integer certificates on empirical counts."""
from fractions import Fraction
from math import lcm
import numpy as np
from decisions import partitions
from interval import decide_interval

def product(a,b):
    """Convolution of two quadratic coefficient triples in increasing order."""
    x,y,z=a
    u,v,w=b
    return (x*u,x*v+y*u,x*w+y*v+z*u,y*w+z*v,z*w)

def curves(counts,lo,hi):
    """Homogenize p=(lo+hi*z)/(1+z) and clear common denominators."""
    den=lcm(lo.denominator,hi.denominator)
    r,s=int(lo*den),int(hi*den)
    P,N=int(counts[0][0]),int(counts[0][1])
    for tp,fp in counts:
        def parts(a):
            x=a*tp*N
            y=(den-a)*(N-fp)*P
            return x,y,a*P*N+x+(den-a)*fp*P,(den-a)*P*N+y+a*(P-tp)*N
        x,y,u,v=parts(r)
        X,Y,U,V=parts(s)
        yield ((x*v+y*u,x*V+X*v+y*U+Y*u,X*V+Y*U),(u*v,u*V+U*v,U*V))

def certify(counts,i,b,lo,hi,depth):
    """Negative coefficients are inconclusive. Bisect unresolved intervals."""
    cd=list(curves(counts,lo,hi))
    n,d=cd[i]
    # b + M_i - M_j after clearing the denominators.
    plus=tuple(b.numerator*x+b.denominator*y for x,y in zip(d,n))
    times=tuple(b.denominator*x for x in d)
    for a,h in cd:
        left=product(plus,h)
        right=product(times,a)
        if any(x<y for x,y in zip(left,right)):
            if not depth or sum(left)<sum(right): return False
            mid=(lo+hi)/2
            return certify(counts,i,b,lo,mid,depth-1) and certify(counts,i,b,mid,hi,depth-1)
    return True

def count_menu(y,q):
    y=np.asarray(y)
    q=np.asarray(q)
    if (y.ndim!=1 or y.shape!=q.shape or set(np.unique(y))!={0,1}
        or not np.isfinite(q).all() or q.min()<0 or q.max()>1):
        raise ValueError('Expected binary labels and paired probabilities')
    cut,t,f=partitions(y,q)
    counts=list(zip(np.rint(t*y.sum()).astype(int).tolist(),
                    np.rint(f*(len(y)-y.sum())).astype(int).tolist()))
    return cut,counts

def endpoint(cuts,counts,lo,hi):
    scores=list(curves(counts,lo,hi))
    a=[Fraction(n[0],d[0]) for n,d in scores]
    z=[Fraction(n[2],d[2]) for n,d in scores]
    ma,mz=max(a),max(z)
    loss=[max(ma-x,mz-y) for x,y in zip(a,z)]
    b=min(loss)
    i=min((k for k,v in enumerate(loss) if v==b),key=lambda k:abs(cuts[k]-.5))
    return i,b

def solve(y,oof,lo=.05,hi=.5,depth=3,k=256):
    """Return policy, certificate status, endpoint lower bound and endpoint cut.
    A failed certificate triggers the log-odds grid with its approximation bound.
    """
    lo,hi=Fraction(str(lo)),Fraction(str(hi))
    if not 0<lo<hi<1 or depth<0: raise ValueError('Invalid interval or depth')
    cuts,counts=count_menu(y,oof)
    i,b=endpoint(cuts,counts,lo,hi)
    simple=certify(counts,i,b,lo,hi,0)
    if simple or (depth and certify(counts,i,b,lo,hi,depth)):
        return float(cuts[i]),'direct' if simple else 'split',b,float(cuts[i])
    fallback=decide_interval(y,oof,float(lo),float(hi),k=k)['R']
    return fallback,'grid',b,float(cuts[i])

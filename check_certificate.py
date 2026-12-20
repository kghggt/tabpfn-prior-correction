"""Independent check by integer interpolation, without certified.py.
Reconstruct every polynomial at z=0,1,-1,2,infinity. Return coefficients
scaled by six. All counts use direct sorted-class score lookups.
"""
import numpy as np
import pandas as pd
from math import gcd
from protocol import ROOT

def verify(y,q,cut,l,h):
    a=np.sort(q[y==1]);b=np.sort(q[y==0])
    levels=np.unique(q)
    cuts=np.r_[-1,(levels[1:]+levels[:-1])/2,1,cut]
    m,n=len(a),len(b)
    t=(m-np.searchsorted(a,cuts,side='right')).astype(object)
    f=(n-np.searchsorted(b,cuts,side='right')).astype(object)
    def evaluate(j,k):
        pos=j*l+k*h
        neg=20*(j+k)-pos
        tp=pos*n*t
        tn=neg*m*(n-f)
        err=pos*n*(m-t)+neg*m*f
        den=(2*tp+err)*(2*tn+err)
        return den-(j+k)*20*m*n*err,den
    ends=[evaluate(1,0),evaluate(0,1)]
    losses=[]
    for num,den in ends:
        best=max(range(len(num)),key=lambda i:num[i]/den[i])
        assert np.all(num[best]*den>=num*den[best])
        losses.append((num[best]*den-num*den[best],den[best]*den))
    u,v=losses[0];w,x=losses[1]
    r,s=(u[-1],v[-1]) if u[-1]*x[-1]>=w[-1]*v[-1] else (w[-1],x[-1])
    assert ((u*s>=v*r)|(w*s>=x*r)).all()
    g=gcd(r,s);r//=g;s//=g
    def pol(pair):
        num,den=pair
        return r*den*den[-1]+s*(num[-1]*den-den[-1]*num)
    p0,p4=map(pol,ends)
    a1=pol(evaluate(1,1))-p0-p4
    a2=pol(evaluate(1,-1))-p0-p4
    twice2=a1+a2
    six3=pol(evaluate(1,2))-p0-16*p4-2*twice2-(a1-a2)
    six1=3*(a1-a2)-six3
    assert all((x>=0).all() for x in (p0,p4,six1,twice2,six3))
    return r/s

if __name__=='__main__':
    df=pd.read_csv(ROOT/'results'/'cert_cells.csv',float_precision='round_trip')
    assert len(df)==3600
    for (p,i,s),block in df.groupby(['panel','id','seed']):
        with np.load(ROOT/'runs'/p/f'{i}_{s}_five.npz') as f:
            d=dict(f)
        for row in block.itertuples():
            assert row.certified=='direct'
            val=verify(d['y_train'],d[row.model+'_oof'],row.decision,round(20*row.lo),round(20*row.hi))
            assert abs(row.lower-val)<1e-13
    print('All 3600 lower bounds and quartic certificates verified independently.')

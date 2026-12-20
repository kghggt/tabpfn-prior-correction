"""Refine only the unresolved cases in the binomial stress test."""
import numpy as np
import pandas as pd
from scipy.special import logit
from pilot import bounds
from certified import solve
from decisions import macro,partitions
from interval import grid
from protocol import ROOT
RES=ROOT/'results'

def run():
    df=pd.read_csv(RES/'prior_cells.csv')
    rows=[]
    for row in df[df.grid>0].itertuples():
        remaining=row.grid
        with np.load(ROOT/'runs'/'follow'/f'{row.id}_{row.seed}_five.npz') as z:
            y=z['y_train']; q=z[row.model+'_oof']
        cut,t,f=partitions(y,q)
        for x in sorted(range(101),key=lambda k:min(k,100-k)):
            l,h=bounds(x)
            c,status,b,e=solve(y,q,l,h)
            if status!='grid':continue
            remaining-=1
            ids=[np.flatnonzero(cut==v)[0] for v in [e,c]]
            worst=np.zeros(2)
            for p in np.array_split(grid(4096,l,h),32):
                score=macro(t,f,p)
                loss=score.max(axis=1,keepdims=True)-score[:,ids]
                worst=np.maximum(worst,loss.max(axis=0))
            advantage=worst[0]-worst[1]
            slack=(logit(h)-logit(l))/(8*4096)
            rows.append(dict(id=row.id,seed=row.seed,model=row.model,x=x,lo=l,hi=h,
                             endpoint=e,cut=c,changed=int(e!=c),endpoint_bound=float(b),
                             endpoint_loss=worst[0],grid_loss=worst[1],gain=advantage,
                             slack=slack,strict_gain=int(advantage>slack+1e-10)))
            if remaining==0:break
        assert remaining==0
    out=pd.DataFrame(rows)
    assert len(out)==df.grid.sum()
    out.to_csv(RES/'fallback.csv',index=False)
    print(out[['changed','strict_gain']].sum(),out.gain.max(),out.x.value_counts())
if __name__=='__main__':run()

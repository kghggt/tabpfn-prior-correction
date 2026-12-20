"""Post hoc checks, separate from the locked study. Run from experiments.
Read frozen 5% cells. Compare endpoint regret with the archived 257-point
selection. Test fixed policies outside or within their design range on the
18 follow-up tasks. This procedure does not modify submission files.
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from interval import decide_interval, grid
from decisions import macro, partitions, rates

def audit():
    rows=[]
    shifts=[]
    for tag,file in [('follow','follow_cells'),('core','range_cells')]:
        df=pd.read_csv(ROOT/'results'/(file+'.csv'),float_precision='round_trip')
        if tag=='follow':
            df['lo'],df['hi']=.05,.50
        assert not df.duplicated(['id','seed','model','lo','hi']).any()
        for (did,seed),block in df.groupby(['id','seed']):
            with np.load(ROOT/'runs'/tag/f'{did}_{seed}_five.npz') as f:
                z=dict(f)
            for a in block.itertuples():
                y=z['y_train']
                oof=z[a.model+'_oof']
                q=z[a.model+'_test']
                truth=z['y_test']
                c=decide_interval(y,oof,a.lo,a.hi,k=1)['R']
                original=decide_interval(y,oof,a.lo,a.hi,k=256)['R']
                assert original==a.cut_R
                key=dict(panel=tag,id=did,seed=seed,model=a.model)
                rows.append(dict(**key,lo=a.lo,hi=a.hi,endpoint=c,full=original,
                                 same_cut=int(c==original),same_labels=int(np.array_equal(q>c,q>original))))
                if tag!='follow' or a.model not in ['icl','pfn']: continue
                _,t,f=partitions(truth,q)
                for lo,hi in [(.05,.50),(.05,.20),(.20,.50),(.01,.05)]:
                    # All fixed choices are from the broad [.05,.50] design.
                    # A separate policy has access to the correct range only.
                    fixed={k:getattr(a,'cut_'+k) for k in 'RVAWG'}
                    fixed['R_with_range']=decide_interval(y,oof,lo,hi)['R']
                    p=grid(512,lo,hi)
                    env=macro(t,f,p).max(axis=1)
                    loss={k:(env-macro(*rates(truth,q,v),p[:,0])).max()
                          for k,v in fixed.items()}
                    if (lo,hi)==(.05,.50): assert abs(loss['R']-a.loss_R)<1e-12
                    shifts.append(dict(**key,lo=lo,hi=hi,**loss))
    cols=['panel','lo','hi']
    d=pd.DataFrame(rows)
    sums=d.groupby(cols).agg(tasks=('id','nunique'),fits=('id','size'),
                             same_cut=('same_cut','sum'),same_labels=('same_labels','sum'))
    assert len(d)==3600 and len(shifts)==720
    tasks=pd.DataFrame(shifts).groupby(cols+['id'])[['R','V','A','W','G','R_with_range']].mean()
    losses=tasks.groupby(level=cols).mean()
    for name,data in [('endpoint_check',sums),('range_check',losses)]:
        print(data.to_string())
        data.to_csv(HERE/(name+'.csv'))

if __name__=='__main__': audit()

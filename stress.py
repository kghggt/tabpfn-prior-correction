"""Descriptive robustness checks on the follow-up task-level differences."""
import sys
import numpy as np
import pandas as pd
from extend_tables import read,emit
from inference import holm

def exact(x):
    assert len(x)==18
    hit=np.zeros(x.shape[1])
    limit=abs(x.sum(axis=0))-1e-12
    for i in range(0,2**18,4096):
        ids=np.arange(i,i+4096,dtype=np.int64)
        signs=1-2*((ids[:,None]>>np.arange(18))&1)
        hit+=(abs(signs@x)>=limit).sum(axis=0)
    return hit/2**18

if __name__=='__main__':
    d=read('follow_deltas').set_index('source')
    p=exact(d.to_numpy())
    loo=(d.sum()-d)/(len(d)-1)
    # Two overlapping concerns: order/grouped observations and artificial tasks.
    grouped=['735','841','976','40922','42493','43946']
    synthetic=['881','1547','40680','40693','40706']
    out=pd.DataFrame(dict(contrast=d.columns,exact=p,exact_holm=holm(p),
                     loo_min=loo.min().values,loo_max=loo.max().values,
                     omit_grouped=d.drop(index=grouped).mean().values,
                     omit_constructed=d.drop(index=synthetic).mean().values))
    emit(out,'follow_stress','--verify' in sys.argv)
    print(out.round(6).to_string(index=False))

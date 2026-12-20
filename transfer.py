"""Post hoc check with a comparator that tunes only on labelled training folds."""
import numpy as np
import pandas as pd
from protocol import ROOT
from decisions import macro, partitions
from interval import POLICIES,grid
from extend_tables import emit,read,group
import sys

def cells():
    d=read('follow_cells')
    out=[]
    p=grid(512)
    for (did,s),block in d.groupby(['id','seed']):
        with np.load(ROOT/'runs'/'follow'/f'{did}_{s}_five.npz') as f:
            a=dict(f)
        for row in block.to_dict('records'):
            m=row['model']
            cuts,t,v=partitions(a['y_train'],a[m+'_oof'])
            q=a[m+'_test']
            scores=macro(t,v,p)
            # Nearest .5 and then smallest cut on a numerical tie.
            tied=scores>=scores.max(axis=1,keepdims=True)-1e-12
            idx=np.where(tied,abs(cuts-.5),np.inf).argmin(axis=1)
            y=a['y_test']
            rates=[(q[y==i][None,:]>cuts[idx,None]).mean(axis=1) for i in [1,0]]
            reference=macro(*rates,p[:,0])
            rec={k:row[k] for k in ['id','source','seed','model']}
            for j in POLICIES:
                z=macro(row['t_'+j],row['f_'+j],p[:,0])
                rec['adaptive_'+j]=max(0.,(reference-z).max())
            out.append(rec)
    return pd.DataFrame(out)

if __name__=='__main__':
    verify='--verify' in sys.argv
    d=read('adaptive_cells') if verify else cells()
    if not verify: emit(d,'adaptive_cells',False)
    assert len(d)==360 and not d.duplicated(['id','seed','model']).any()
    _,df=group(d,[],['adaptive_'+j for j in POLICIES])
    emit(df,'adaptive_summary',verify)
    print(df.round(4).to_string(index=False))

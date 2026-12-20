"""Matched timing of threshold selection only. Re-run on the evaluation host."""
from time import perf_counter_ns
import platform
import numpy as np
import pandas as pd
from certified import solve
from interval import grid,choose
from decisions import partitions,macro
def grid_only(y,oof,k):
    c,t,f=partitions(y,oof)
    m=macro(t,f,grid(k))
    return choose(c,-(m.max(1,keepdims=True)-m).max(0))
from protocol import ROOT
if __name__=='__main__':
    df=pd.read_csv(ROOT/'results'/'follow_cells.csv')
    rows=[]
    for i,r in enumerate(df[df.model.isin(['pfn','icl'])].itertuples()):
        with np.load(ROOT/'runs'/'follow'/f'{r.id}_{r.seed}_five.npz') as f:
            args=f['y_train'],f[r.model+'_oof']
        methods={'endpoints':lambda:grid_only(*args,1),
                 'certified':lambda:solve(*args)[0],
                 'grid257':lambda:grid_only(*args,256)}
        for name in np.random.default_rng(i).permutation(list(methods)):
            fn=methods[name]
            assert abs(fn()-r.cut_R)<1e-12
            elapsed=[]
            for _ in range(3):
                start=perf_counter_ns();fn();elapsed.append((perf_counter_ns()-start)/1e6)
            rows.append(dict(id=r.id,seed=r.seed,model=r.model,method=name,ms=np.median(elapsed),cpu=platform.machine()))
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'results'/'timing.csv',index=False)
    print(table.groupby('method').ms.median())

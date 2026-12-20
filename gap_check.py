"""Exploratory differences between learner groups at common training rates."""
import sys
import numpy as np
import pandas as pd
from extend_tables import read,emit
if __name__=='__main__':
    df=read('sweep_gaps')
    g=df.pivot(index='source', columns=['model','train'], values='gap')
    d=g['N']-g['C']
    assert d.shape==(38,5)
    rng=np.random.default_rng(309)
    boot=rng.integers(0,len(d),(10000,len(d)))
    lo,hi=np.quantile(d.to_numpy()[boot].mean(axis=1),[.025,.975],axis=0)
    table=pd.DataFrame(dict(train=d.columns,delta=d.mean().values,low=lo,high=hi))
    emit(table,'sweep_differences','--verify' in sys.argv)
    print(table.to_string(index=False))

"""Exploratory range sensitivity on original paired external tasks."""
import numpy as np
import pandas as pd
from additions import RES
from analyze import panel
from protocol import ROOT,SEEDS,MODELS
from interval import decide_interval, assess

def run():
    df=panel()
    rows=[]
    for row in df[(df.panel=='external')&df.paired].itertuples():
        for s in SEEDS:
            with np.load(ROOT/'runs'/'core'/f'{row.id}_{s}_five.npz') as z:
                d=dict(z)
            for m in MODELS:
                for lo,hi in ((.05,.2),(.05,.5),(.2,.5)):
                    c=decide_interval(d['y_train'],d[m+'_oof'],lo,hi)
                    values=assess(c,d['y_test'],d[m+'_test'],lo,hi)
                    rows.append(dict(id=row.id,source=row.source,model=m,seed=s,lo=lo,hi=hi,**values))
    pd.DataFrame(rows).to_csv(RES/'range_cells.csv',index=False)
if __name__=='__main__': run()

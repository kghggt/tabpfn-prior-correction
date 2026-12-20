"""Audit decision equivalence and certify the continuous optimum."""
import pandas as pd
import numpy as np
from certified import solve
from protocol import ROOT
from pathlib import Path
from argparse import ArgumentParser
RES=ROOT/'results'

def audit(file,tag):
    df=pd.read_csv(RES/(file+'_cells.csv'),float_precision='round_trip')
    if tag=='follow': df['lo'],df['hi']=.05,.5
    rows=[]
    for (did,seed),g in df.groupby(['id','seed']):
        with np.load(ROOT/'runs'/tag/f'{did}_{seed}_five.npz') as z:
            d=dict(z)
        for r in g.itertuples():
            q=d[r.model+'_test']
            c,status,b,e=solve(d['y_train'],d[r.model+'_oof'],r.lo,r.hi)
            rows.append(dict(panel=tag,id=did,seed=seed,model=r.model,lo=r.lo,hi=r.hi,
                     certified=status,lower=float(b),endpoint=e,decision=c,archived=r.cut_R,
                     same=int(c==r.cut_R),same_labels=int(np.array_equal(q>c,q>r.cut_R))))
    return pd.DataFrame(rows)

def report(df):
    assert len(df)==3600 and not df.duplicated(['panel','id','seed','model','lo','hi']).any()
    assert df.certified.isin(['direct','split','grid']).all()
    return df.assign(direct=df.certified.eq('direct').astype(int),
                     split=df.certified.eq('split').astype(int),
                     fallback=df.certified.eq('grid').astype(int)).groupby(['panel','lo','hi']).agg(
        fits=('id','size'),direct=('direct','sum'),split=('split','sum'),fallback=('fallback','sum'),
        same=('same','sum'),same_labels=('same_labels','sum')).reset_index()
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    a=ap.parse_args()
    paths=[RES/'cert_cells.csv',RES/'cert_summary.csv']
    if a.verify:
        df=pd.read_csv(paths[0])
        pd.testing.assert_frame_equal(report(df),pd.read_csv(paths[1]))
    else:
        df=pd.concat([audit('follow','follow'),audit('range','core')],ignore_index=True)
        df.to_csv(paths[0],index=False)
        report(df).to_csv(paths[1],index=False)
    print(report(df).to_string(index=False))

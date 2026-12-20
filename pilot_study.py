"""Exact binomial averaging on the original 18 follow-up tasks."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from concurrent.futures import ProcessPoolExecutor
from argparse import ArgumentParser
from protocol import ROOT
from interval import assess
from decisions import partitions,macro,rates,TARGETS
from pilot import prior_rules,averages
RES=ROOT/'results'

def run(row):
    with np.load(ROOT/'runs'/'follow'/f"{row['id']}_{row['seed']}_five.npz") as z:
        y=z['y_train'];o=z[row['model']+'_oof'];q=z[row['model']+'_test'];truth=z['y_test']
    ps=np.asarray(TARGETS)
    menu=partitions(truth,q)
    envelope=macro(menu[1],menu[2],ps[:,None]).max(axis=1)
    mass=binom.pmf(np.arange(101),100,ps[:,None])
    assert np.allclose(mass.sum(axis=1),1)
    losses={k:np.zeros(7) for k in ['Point','Pilot']}
    stages={'direct':0,'split':0,'grid':0}
    for x in range(101):
        choices,status,lo,hi=prior_rules(y,o,x)
        stages[status]+=1
        for k,u in choices.items():
            losses[k]+=mass[:,x]*(envelope-macro(*rates(truth,q,u),ps))
    for k in ['R','V','U','G']:
        losses[k]=envelope-macro(row['t_'+k],row['f_'+k],ps)
    key={k:row[k] for k in ['id','seed','model']}
    extra=assess(averages(y,o),truth,q)
    df=pd.DataFrame(dict(**key,p=ps,**losses))
    return df,dict(**key,**stages,**extra,loss_R=row['loss_R'],loss_G=row['loss_G'])

def tables(d,e):
    assert len(d)==1260 and len(e)==180
    assert not d.duplicated(['id','model','seed','p']).any()
    assert not e.duplicated(['id','model','seed']).any()
    assert (e[['direct','split','grid']].sum(axis=1)==101).all()
    return (d.groupby('p')[['Point','Pilot','R','V','U','G']].mean().reset_index(),
        e[['loss_R','loss_G','loss_LinAvg','loss_LogAvg']].mean().to_frame('mean').reset_index())
if __name__=='__main__':
    ap=ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if not args.verify:
        df=pd.read_csv(RES/'follow_cells.csv',float_precision='round_trip')
        with ProcessPoolExecutor(max_workers=6) as pool:
            rows=list(pool.map(run,df[df.model.isin(['pfn','icl'])].to_dict('records')))
        pd.concat([r[0] for r in rows]).to_csv(RES/'pilot_cells.csv',index=False)
        pd.DataFrame([r[1] for r in rows]).to_csv(RES/'prior_cells.csv',index=False)
    d=pd.read_csv(RES/'pilot_cells.csv')
    e=pd.read_csv(RES/'prior_cells.csv')
    print(e[['direct','split','grid']].sum())
    for n,table in zip(['pilot','prior'],tables(d,e)):
        path=RES/(n+'_summary.csv')
        if args.verify: pd.testing.assert_frame_equal(pd.read_csv(path),table)
        else:table.to_csv(path,index=False)
        print(table.round(6).to_string(index=False))

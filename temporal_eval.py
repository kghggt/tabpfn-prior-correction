"""Replay temporal predictions, pilot and observed future decisions."""
import argparse,json
import numpy as np
import pandas as pd
from temporal import data,split,NAMES,RUN,ROOT,SEEDS,MODELS,digest
from protocol import folds
from certified import solve
from interval import assess,decide_interval
from pilot import averages,prior_rules
from decisions import decide

RES=ROOT/'results'
RULES=['D','U','V','J','G','A','W','LinAvg','LogAvg','End','R','T','Point','Pilot']

def run():
    config=json.loads((RES/'run.json').read_text())
    manifest=pd.read_csv(ROOT/'temporal.csv').set_index('task')
    files=[];rows=[]
    for name in NAMES:
        x,y,blocks,meta=data(name)
        assert manifest.loc[name,'digest']==meta['digest']
        for seed in SEEDS:
            arms,prior,test=split(y,blocks,seed)
            assert set(y[test])=={0,1}
            for arm,train in arms.items():
                path=RUN/f'{name}_{seed}_{arm}.npz'
                with np.load(path) as z:
                    d=dict(z)
                assert json.loads(d['config'].item())==config
                assert d['version'].item()==digest(ROOT/'temporal.py') and d['input'].item()==meta['digest']
                for k,v in dict(train_idx=train,y_train=y[train],test_idx=test,y_test=y[test],
                                pilot=prior,ypilot=y[prior]).items():
                    np.testing.assert_array_equal(d[k],v)
                for i,(_,val) in enumerate(folds(y[train],seed)):
                    np.testing.assert_array_equal(np.flatnonzero(d['fold']==i),val)
                assert len(np.unique(np.r_[train,prior,test]))==1500
                files.append(dict(file=path.relative_to(ROOT),sha256=digest(path)))
                for model in MODELS:
                    q=d[model+'_test'];o=d[model+'_oof'];yt=y[train]
                    assert q.shape==(600,) and o.shape==(800,) and np.all((np.r_[q,o]>=0)&(np.r_[q,o]<=1))
                    cuts=decide_interval(yt,o)
                    r,status,b,e=solve(yt,o)
                    same=int(cuts['R']==r)
                    cuts['R']=r;cuts['End']=e
                    cuts.update(averages(yt,o))
                    pilot,stage,lo,hi=prior_rules(yt,o,int(y[prior].sum()))
                    cuts.update(pilot)
                    cuts['T']=decide(yt,o,d['fold'],q)[0]['transport']
                    assert set(cuts)==set(RULES)
                    scores=assess(cuts,y[test],q)
                    for k,cut in cuts.items():
                        pred=q>cut
                        cm=np.bincount(2*y[test]+pred,minlength=4)
                        a,c,v,w=cm
                        val=w/(2*w+c+v)+a/(2*a+c+v)
                        assert abs(val-scores['observed_'+k])<1e-12
                    rows.append(dict(task=name,seed=seed,arm=arm,model=model,train=yt.mean(),
                         pilot=y[prior].mean(),prevalence=y[test].mean(),lo=lo,hi=hi,
                         covers=int(lo<=y[test].mean()<=hi),source_certificate=status,
                         pilot_certificate=stage,agrees=same,**scores))
    pd.DataFrame(files).to_csv(RES/'temporal_files.csv',index=False)
    pd.DataFrame(rows).to_csv(RES/'temporal_cells.csv',index=False)

def summarize():
    d=pd.read_csv(RES/'temporal_cells.csv',float_precision='round_trip')
    assert set(d.task)==set(NAMES) and set(d.seed)==set(SEEDS) and set(d.arm)=={'five','natural'}
    assert set(d.model)==set(MODELS)
    assert len(d)==400 and not d.duplicated(['task','seed','arm','model']).any()
    assert d.groupby(['task','seed'])[['pilot','prevalence']].nunique().eq(1).all().all()
    d['family']=np.where(d.model.isin(['pfn','icl']),'N','C')
    cols=['train','pilot','prevalence','lo','hi','covers']+[a+k for a in ('observed_','loss_') for k in RULES]
    assert np.isfinite(d[cols]).all().all()
    t=d.groupby(['task','arm','family'])[cols].mean().reset_index()
    avg=t.groupby(['arm','family'])[cols].mean().reset_index()
    model=d.groupby(['arm','model'])[cols].mean().reset_index()
    print(avg[['arm','family']+['observed_'+k for k in RULES]].round(4).to_string(index=False))
    print('Pilot coverage',int(d.drop_duplicates(['task','seed']).covers.sum()),'of 50')
    print(d.source_certificate.value_counts().to_dict(),d.pilot_certificate.value_counts().to_dict())
    return [('temporal_tasks',t),('temporal_summary',avg),('temporal_models',model)]

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--verify',action='store_true')
    args=ap.parse_args()
    if not args.verify:run()
    for name,table in summarize():
        path=RES/(name+'.csv')
        if args.verify:pd.testing.assert_frame_equal(table,pd.read_csv(path))
        else:table.to_csv(path,index=False)

"""Run-level follow-up audit. Original score files and primary tests are read-only."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
from analyze import check_file
from decisions import macro, decide, rates
from interval import assess, decide_interval, boundary
import follow
import sweep
from protocol import ROOT, MODELS, SEEDS, load, outer

RES=ROOT/'results'
def cells(tag,manifest):
    config=json.loads((RES/'run.json').read_text())
    if tag=='sweep':
        rows=sweep.candidates()
    elif tag=='follow':
        rows=follow.sample()
    else: raise ValueError(tag)
    for row in rows.itertuples():
        if tag=='sweep':
            _,y,splits=sweep.inputs(row)
            if not all(g for g,t in splits.values()): continue
        else:
            _,y,info=load(row.id)
            assert info['sha256']==row.sha256 and info['meta_sha256']==row.meta_sha256
            splits={s:outer(y,s) for s in SEEDS}
        for s,(g,test) in splits.items():
            for arm in (sweep.RATES if tag=='sweep' else ['five']):
                fit=g[arm]
                path=ROOT/'runs'/tag/f'{row.id}_{s}_{arm}.npz'
                with np.load(path,allow_pickle=False) as data:
                    d=dict(data)
                assert json.loads(d['config'].item())==config
                check_file(d,row,s,arm)
                for name,v in dict(train_idx=fit,test_idx=test,y_train=y[fit],y_test=y[test]).items():
                    np.testing.assert_array_equal(d[name],v)
                if tag=='sweep':
                    assert d['sweep'].item()==sweep.digest() and len(fit)==500
                    assert 100*d['y_train'].sum()==arm*len(fit)
                    with np.load(ROOT/'runs'/'core'/f'{row.id}_{s}_five.npz') as core:
                        np.testing.assert_array_equal(d['test_idx'],core['test_idx'])
                manifest.append(dict(file=path.relative_to(ROOT),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                for m in MODELS:
                    key=dict(id=row.id,source=row.source,dataset=row.dataset,seed=s,model=m,
                             n=len(fit),nt=len(test),train=y[fit].mean(),p=y[test].mean())
                    yield key,d['y_train'],d[m+'_oof'],d['fold'],d[m+'_test'],d['y_test']

def sweep_row(y,oof,fold,q,truth):
    cuts,diag=decide(y,oof,fold,q)
    out=dict(estimate=diag['estimate'])
    for rule,c in cuts.items():
        t,f=rates(truth,q,c)
        out.update({'cut_'+rule:c,'t_'+rule:t,'f_'+rule:f,
                    rule:macro(t,f,truth.mean()),'matched_'+rule:macro(t,f,y.mean())})
    return out

def follow_row(y,oof,fold,q,truth):
    cuts=decide_interval(y,oof)
    out=assess(cuts,truth,q)
    # Always compare the smaller and larger cutoff in this order.
    a,b=sorted([cuts['U'],cuts['V']])
    for x,w,prefix in [(y,oof,'valid'),(truth,q,'test')]:
        tag,root=boundary(*rates(x,w,a),*rates(x,w,b))
        out[prefix+'_pattern']=tag
        out[prefix+'_root']=root
    return out

def run(tag):
    manifest=[]
    fn=follow_row if tag=='follow' else sweep_row
    df=pd.DataFrame([{**k,**fn(*args)} for k,*args in cells(tag,manifest)])
    assert not df.duplicated(['id','seed','model','train']).any()
    print(tag,len(df),'model vectors',df.id.nunique(),'IDs',df.source.nunique(),'sources')
    df.to_csv(RES/(tag+'_cells.csv'),index=False)
    pd.DataFrame(manifest).to_csv(RES/(tag+'_files.csv'),index=False)
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tags',nargs='+',choices=['sweep','follow'])
    for tag in ap.parse_args().tags: run(tag)

"""Portable verification of new per-cell tables and source-level comparisons."""
import argparse
import numpy as np
import pandas as pd
from additions import RES
from interval import POLICIES, COMPARATORS
from decisions import macro, RULES
from inference import tests
from protocol import MODELS,SEEDS,ROOT
from follow import sample
from sweep import RATES,candidates

def read(name):
    return pd.read_csv(RES/(name+'.csv'),dtype={'source':str},float_precision='round_trip')
def emit(df,name,verify):
    if verify:
        pd.testing.assert_frame_equal(df.reset_index(drop=True),read(name),check_dtype=False,atol=1e-11,rtol=1e-11)
        print(name,'verified')
    else: df.to_csv(RES/(name+'.csv'),index=False)
def group(df,fields,measures):
    def aggregate(d):
        keys=fields+['model','source','id']
        return d.groupby(keys)[measures].mean().groupby(level=keys[:-1]).mean().reset_index()
    bymodel=aggregate(df)
    families=aggregate(df.assign(model=np.where(df.model.isin(['pfn','icl']),'N','C')))
    g=pd.concat([bymodel,families],ignore_index=True)
    return g,g.groupby(fields+['model'])[measures].mean().reset_index()

def checkcells(d,ids,fields,expected):
    assert set(d.id)==set(ids) and set(d.seed)==set(SEEDS) and set(d.model)==set(MODELS)
    keys=['id','seed','model']+fields
    assert len(d)==len(ids)*len(MODELS)*len(SEEDS)*expected and not d.duplicated(keys).any()
    assert d.groupby('id').source.nunique().eq(1).all()
    assert np.isfinite(d.drop(columns=['valid_root','test_root'],errors='ignore').select_dtypes('number')).all().all()

def interval_tables(tag,verify=False):
    d=read(tag+'_cells')
    if tag=='follow':
        checkcells(d,sample().id,[],1)
        d['lo']=.05
        d['hi']=.50
    else:
        checkcells(d,candidates().id,['lo','hi'],3)
        assert set(zip(d.lo,d.hi))=={(.05,.2),(.05,.5),(.2,.5)}
    metrics=[]
    for j in POLICIES:
        a,b=d['t_'+j],d['f_'+j]
        z=np.minimum(macro(a,b,d.lo),macro(a,b,d.hi))
        np.testing.assert_allclose(z,d['floor_'+j],atol=1e-12)
        assert d['loss_'+j].between(-1e-12,1+1e-12).all()
        metrics.extend([m+j for m in ['loss_','floor_','observed_']])
        if tag=='follow':
            np.testing.assert_allclose(macro(a,b,d.p),d['observed_'+j],atol=1e-12)
    g,df=group(d,['lo','hi'],metrics)
    emit(df,tag+'_summary',verify)
    if tag=='follow':
        a=g[g.model.eq('N')].set_index('source')
        effects=pd.DataFrame({j+' minus R':a['loss_'+j]-a.loss_R for j in COMPARATORS})
        emit(effects.reset_index(),'follow_deltas',verify)
        emit(tests(effects),'follow_tests',verify)
        print(tests(effects).round(5).to_string(index=False))
        for t in ['valid','test']:
            print(t,d[d.model.isin(['pfn','icl'])][t+'_pattern'].value_counts().to_dict())
        neural=d[d.model.isin(['pfn','icl'])]
        print('joint crosses',len(neural.dropna()),'median abs err',(neural.valid_root-neural.test_root).abs().median())
    print(df[df.model.isin(['N','C'])][['lo','hi','model']+['loss_'+j for j in POLICIES]].round(4).to_string(index=False))

def sweep_tables(verify=False):
    d=read('sweep_cells')
    ids=pd.read_csv(ROOT/'sweep_ids.csv').id
    checkcells(d,ids,['train'],len(RATES))
    assert set(d.train)=={r/100 for r in RATES} and d.n.eq(500).all()
    assert d.groupby(['id','seed']).p.nunique().eq(1).all()
    metrics=[]
    for j in RULES:
        for pre,mix in [('',d.p),('matched_',d.train)]:
            np.testing.assert_allclose(macro(d['t_'+j],d['f_'+j],mix),d[pre+j],atol=1e-12)
            metrics.append(pre+j)
    d['gap']=d.uniform-d.oof
    d['matched_gap']=d.matched_uniform-d.matched_oof
    g,df=group(d,['train'],metrics+['gap','matched_gap'])
    emit(df,'sweep_summary',verify)
    emit(g[['train','model','source','gap','matched_gap']],'sweep_gaps',verify)
    print(df[df.model.isin(['N','C'])][['train','model','uniform','oof','youden','transport','gap','matched_gap']].round(4).to_string(index=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--tags',nargs='+',default=['follow','range','sweep'])
    args=ap.parse_args()
    for tag in args.tags:
        if tag=='sweep': sweep_tables(args.verify)
        else: interval_tables(tag,args.verify)

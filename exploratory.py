"""Post hoc effect estimates. Kept separate from the six locked tests."""
import numpy as np
import pandas as pd
from analyze import ROOT, collapse
from decisions import macro


def extra(dest=None):
    if dest is None:
        dest = ROOT/"results"
    d=pd.read_csv(ROOT/'results/scores.csv',dtype={'source':str},float_precision='round_trip')
    d=d[(d.panel=='external')&(d.arm=='five')].copy()
    d['family']=np.where(d.model.isin(['pfn','icl']),'N','C')
    d['uv_at_five']=macro(d.tpr_uniform,d.fpr_uniform,.05)-macro(d.tpr_oof,d.fpr_oof,.05)
    d['uv_shift_component']=d.uniform-d.oof-d.uv_at_five
    d['uk']=d.uniform-d.known_prevalence
    d['kv']=d.known_prevalence-d.oof
    d['ut']=d.uniform-d.transport
    d['uj']=d.uniform-d.youden
    d['uv']=d.uniform-d.oof
    d['abs_uk']=abs(d.uk)
    metrics=['uv_at_five','uv_shift_component','uk','kv','ut','uj','uv','abs_uk']
    s=collapse(d, metrics, ['family']).set_index(['source','family'])
    n=s.xs('N',level=1)
    c=s.xs('C',level=1)
    rng=np.random.default_rng(2003)
    idx=rng.integers(len(n),size=(10000,len(n)))
    rows=[]
    for fam,table in [('N',n),('C',c),('N minus C',n-c)]:
        for k in metrics:
            x=table[k].values
            a,b=np.quantile(x[idx].mean(axis=1),[.025,.975])
            rows.append(dict(family=fam,metric=k,mean=x.mean(),low=a,high=b))
    out=pd.DataFrame(rows)
    print(out.round(5).to_string(index=False))
    out.to_csv(dest/'exploratory.csv',index=False)
    reversal=(n.uv_at_five< -1e-12)&(n.uv>1e-12)
    n.assign(reversal=reversal).to_csv(dest/'fixed_scores.csv')
    cases=d.groupby(['id','dataset'])[['test_rate','cut_oof','tpr_uniform','fpr_uniform',
          'tpr_oof','fpr_oof','uv_at_five','uv']].mean()
    cases.to_csv(dest/'cases.csv')
    print('negative-to-positive on same scores',int(sum(reversal)))
    print('exact means by model group')
    print(collapse(d,['default','uniform','oof','transport','switch','youden',
                       'batch_mean','known_prevalence'],['family']).groupby('family').mean(numeric_only=True).T)
    return out


if __name__=='__main__':
    extra()

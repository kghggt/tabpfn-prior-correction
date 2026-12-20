"""Exploratory diagnostics added after the protocol lock. No policy selection."""
import numpy as np
import pandas as pd
from scipy.special import logit
from analyze import ROOT, collapse, contrasts
from decisions import macro

# Explicitly post-plan sensitivity. Perfect marginal proxies, IDs, temporal/
# repeated measures, and plausible dependence by related sources.
FLAGGED = {
    451:'deterministic Educational_level',770:'deterministic country_code',
    959:'deterministic health',466:'subject ID',1046:'id and repeated intervals',
    43893:'EmployeeNumber',897:'FICE',930:'FICE',151:'temporal prices',
    717:'temporal mortality',847:'temporal wind',1471:'EEG series',
    970:'book identifier',923:'spatial coordinates',990:'site clusters',
    826:'repeated ratings',470:'teams recur',724:'row and year',
    734:'flight dynamics',846:'flight dynamics',4135:'role IDs',
    1504:'possible derived target indicators'
}


def feature_checks():
    from protocol import load
    from analyze import panel
    rows=[]
    for r in panel().itertuples():
        x,y,_=load(r.id)
        perfect=[]
        for c in x:
            if 1<x[c].nunique()<min(100,len(y)/8):
                z=pd.DataFrame({'v':x[c],'y':y}).groupby('v',dropna=False).y.mean()
                if (np.minimum(z,1-z)<.0001).all():
                    perfect.append(c)
        rows.append(dict(id=r.id, name=r.dataset, exact_low_cardinality_proxies='|'.join(perfect),
                         sensitivity_flag=FLAGGED.get(r.id,'')))
    return pd.DataFrame(rows)


def secondary(d, dest):
    d=d.copy()
    d['regime']=np.where(d.paired,d.arm,'natural_only')
    true=d.test_rate
    # Decomposition of the U-V difference via the inaccessible true-rate policy.
    d['target_term']=d.known_prevalence-d.oof
    d['residual']=d.uniform-d.known_prevalence
    d['estimation_cost']=d.known_prevalence-d.transport
    d['prior_error']=abs(d.estimate-true)
    d['forecast_error']=abs(d.forecast-(d.uniform-d.default))
    d['uniform_harm']=((d.uniform-d.default)<-.05).astype(float)
    d['uniform_better']=((d.uniform-d.oof)>.0).astype(float)
    d['predict_none']=(d.hard_rate==0).astype(float)
    d['switch_vs_fidelity']=d['switch']-d.fidelity
    d['switch_vs_uniform']=d['switch']-d.uniform
    d['switch_vs_default']=d['switch']-d.default
    d['ba_uv']=d.ba_uniform-d.ba_oof
    d['uv']=d.uniform-d.oof
    d['ud']=d.uniform-d.default
    d['tdiff']=d.transport-d.oof
    d['brier_diff']=d.brier_balanced-d.brier_raw
    d['nll_diff']=d.nll_balanced-d.nll_raw
    d['uv_at_train']=macro(d.tpr_uniform,d.fpr_uniform,d.train_rate)-macro(
        d.tpr_oof,d.fpr_oof,d.train_rate)
    d['uv_shift_term']=d.uv-d.uv_at_train
    d['logodds_distance']=abs(logit(d.train_rate)-logit(true))
    d['bound']=d.logodds_distance/4
    if (abs(d.uv_shift_term)>d.bound+1e-10).any():
        raise ValueError('prevalence bound violated')
    keys=['panel','regime','model']
    ms=list(d.columns[d.columns.get_loc('target_term'):])+['auroc','ap','train_rate','test_rate',
        'val_pos','soft_mean','hard_rate','cut_oof','cut_transport','cut_uniform','fallback']
    s=collapse(d,ms,keys)
    s.groupby(keys)[ms].mean().to_csv(dest/'mechanism.csv')
    new=d[(d.panel=='external')&d.paired].copy()
    clean=new[~new.id.isin(FLAGGED)].copy()
    rows=[]
    for tag,sub in [('caution_removed',clean),('all',new)]:
        c=contrasts(sub)
        rows.append(dict(sample=tag,n=len(c),**c.mean().to_dict()))
    joined=new.copy()
    for cluster,ids in dict(aircraft=[734,846],generators=[725,752,807,727,901],
                            digits=[962,980,1019],pollution=[750,886,717]).items():
        joined.loc[joined.id.isin(ids),'source']=cluster
    c=contrasts(joined)
    rows.append(dict(sample='wider_groups',n=len(c),**c.mean().to_dict()))
    for seed in sorted(new.seed.unique()):
        c=contrasts(new[new.seed==seed])
        rows.append(dict(sample='seed'+str(seed),n=len(c),**c.mean().to_dict()))
    pd.DataFrame(rows).to_csv(dest/'checks.csv',index=False)
    new['family']=np.where(new.model.isin(['icl','pfn']),'neural','conventional')
    ss=collapse(new,ms,['family','arm'])
    ss.groupby(['family','arm'])[ms].mean().to_csv(dest/'families.csv')
    m=ss[ss.family=='neural'].pivot(index='source',columns='arm',values='uv')
    m.to_csv(dest/'paired_sources.csv')
    dir_=(m['natural']<0)&(m['five']>0)
    print('strict direction change in',dir_.sum(),'of',len(m),'sources')
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__=='__main__':
    dest=ROOT/'results'
    secondary(pd.read_csv(dest/'scores.csv',dtype={'source':str}),dest)
    feature_checks().to_csv(dest/'features.csv',index=False)

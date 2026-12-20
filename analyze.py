"""Independent replay of all decisions from frozen row probabilities."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd

from protocol import ROOT, MODELS, SEEDS, folds, load, outer
from decisions import RULES, TARGETS, evaluate, macro
from inference import contrasts, tests

INDEX = ['panel','id','dataset','source','paired','arm','seed','model','derived']


def panel():
    df = pd.read_csv(ROOT/'panel.csv', keep_default_na=False, dtype={'source':str})
    df = df.loc[df.reason==''].copy()
    df['paired'] = df.paired.astype(str).map({'True':True,'False':False})
    if df.paired.isna().any() or df.id.duplicated().any():
        raise ValueError('invalid manifest')
    df['derived'] = df.target.eq('binaryClass')
    return df


def expected(df):
    for r in df.itertuples():
        for seed in SEEDS:
            for arm in (['natural','five'] if r.paired else ['natural']):
                yield r, seed, arm


def check_file(a, row, seed, arm):
    if a['sha256'].item()!=row.sha256 or a['meta_sha256'].item()!=row.meta_sha256:
        raise ValueError('data mismatch')
    y,yt,fold = a['y_train'],a['y_test'],a['fold']
    if len(np.intersect1d(a['train_idx'],a['test_idx'])):
        raise ValueError('split overlap')
    if not all(np.array_equal(np.flatnonzero(fold==i),val)
               for i,(_,val) in enumerate(folds(y,seed))):
        raise ValueError('fold assignment')
    if arm=='five' and y.sum()*20!=len(y):
        raise ValueError('induced prevalence')
    for m in MODELS:
        for part,n in [('oof',len(y)),('test',len(yt))]:
            v=a[m+'_'+part]
            if v.shape!=(n,) or not np.isfinite(v).all() or v.min()<0 or v.max()>1:
                raise ValueError('invalid score vector')


def replay(df, tag, partial, audit):
    folder=ROOT/'runs'/tag
    wanted=list(expected(df))
    paths=[folder/f'{r.id}_{seed}_{arm}.npz' for r,seed,arm in wanted]
    missing=[p.name for p in paths if not p.exists()]
    if missing and not partial:
        raise RuntimeError(f'{len(missing)}/{len(wanted)} missing, e.g. {missing[:3]}')
    print(f'{len(wanted)-len(missing)}/{len(wanted)} cells, {len(missing)} missing',flush=True)
    out, files = [], []
    conf=None
    prev=None
    for (r,seed,arm),path in zip(wanted,paths):
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as a:
            data=dict(a)
        conf = conf or data['config'].item()
        if conf!=data['config'].item():
            raise ValueError(f'mixed configs at {path}')
        check_file(data,r,seed,arm)
        if audit:
            if r.id!=prev:
                frame,labels,info=load(r.id)
                prev=r.id
                if info['sha256']!=r.sha256 or info['meta_sha256']!=r.meta_sha256:
                    raise ValueError('changed data')
            arms,test=outer(labels,seed)
            for k,v in dict(train_idx=arms[arm],test_idx=test,y_train=labels[arms[arm]],
                            y_test=labels[test]).items():
                np.testing.assert_array_equal(v,data[k])
        files.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        for m in MODELS:
            record = evaluate(data['y_train'],data[m+'_oof'],data['fold'],data[m+'_test'],
                              data['y_test'])
            record.update(id=r.id,dataset=r.dataset,source=r.source,panel=r.panel,
                          paired=r.paired,derived=r.derived,arm=arm,seed=seed,model=m)
            out.append(record)
    if not out:
        raise RuntimeError('no predictions')
    cfg=json.loads(conf)
    for name,digest in cfg['code'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('stale predictions for '+name)
    return pd.DataFrame(out),pd.DataFrame(files),cfg


def collapse(d, columns, keys):
    """Equal seeds within task, tasks within source, then sources."""
    return (d.groupby(keys+['source','id'])[columns].mean()
             .groupby(level=keys+['source']).mean().reset_index())


def tables(d, dest):
    # Separate rare / small natural-only tasks from the paired evaluation.
    d=d.copy()
    d['regime']=np.where(d.paired, d.arm, 'natural_only')
    d['abs_prevalence_error']=(d.estimate-d.test_rate).abs()
    d['observed_gain']=d.uniform-d.default
    d['gain_mae']=(d.forecast-d.observed_gain).abs()
    d['switch_loss']=d[['default','uniform']].max(axis=1)-d['switch']
    d['fidelity_loss']=d[['default','uniform']].max(axis=1)-d.fidelity
    d['zero_call']=(d.hard_rate==0).astype(float)
    d['prior_cost']=d.uniform-d.oof
    d['uniform_below_oof_05']=(d.prior_cost<-.05).astype(float)
    d['uniform_above_oof_05']=(d.prior_cost>.05).astype(float)
    measures=[c for c in d if c not in INDEX+['regime']]
    keys=['panel','regime','model']
    sources=collapse(d,measures,keys)
    sources.to_csv(dest/'by_source.csv',index=False)
    summary=sources.groupby(keys)[measures].mean()
    summary.insert(0,'sources',sources.groupby(keys).size())
    summary.insert(0,'tasks',d.groupby(keys).id.nunique())
    summary.to_csv(dest/'summary.csv')
    curve=[]
    for pi in TARGETS:
        for rule in ('default','uniform','oof','youden','holdout'):
            sub = d[d.arm=='five'].copy()
            sub['score'] = macro(sub['tpr_'+rule],sub['fpr_'+rule],pi)
            g=collapse(sub,['score'],['panel','model'])
            g['prevalence'],g['rule']=pi,rule
            curve.append(g)
    pd.concat(curve,ignore_index=True).to_csv(dest/'sweep.csv',index=False)
    primary=contrasts(d)
    primary.to_csv(dest/'contrasts.csv')
    tests(primary).to_csv(dest/'primary.csv',index=False)
    sensitivity = []
    for name,mask in [('marked_binaryClass',d.derived),('other_targets',~d.derived),
                      ('no_grouping',d.id>0)]:
        sub=d[mask].copy()
        if name=='no_grouping':
            sub['source']=sub.id.astype(str)
        cx=contrasts(sub)
        row=dict(subset=name,sources=len(cx),**cx.mean().to_dict())
        sensitivity.append(row)
    pd.DataFrame(sensitivity).to_csv(dest/'sensitivity.csv',index=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true',help='diagnostic only, no tests')
    parser.add_argument('--audit',action='store_true',help='rebuild and verify outer indices')
    parser.add_argument('--tag',default='core')
    args=parser.parse_args()
    dest=ROOT/('cache/partial' if args.partial else 'results')
    dest.mkdir(parents=True,exist_ok=True)
    df=panel()
    data,checksums,config=replay(df,args.tag,args.partial,args.audit)
    data.to_csv(dest/'scores.csv',index=False)
    checksums.to_csv(dest/'files.csv',index=False)
    (dest/'run.json').write_text(json.dumps(config,indent=2)+'\n')
    if not args.partial:
        tables(data,dest)
        print(pd.read_csv(dest/'primary.csv').to_string(index=False))

"""Run one or more locked panel cells. Save probabilities, not selected test scores."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import time
import traceback

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from protocol import ROOT, MODELS, SEEDS, load, outer, encode, folds

WEIGHTS = Path(os.environ.get('NC_WEIGHTS', ROOT/'cache'/'weights'))
CHECKPOINT = {
    'pfn': ('v3/tabpfn-v3-classifier-v3_default.ckpt',
            'd0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988'),
    'icl': ('tabicl-classifier-v2-20260212.ckpt',
            'bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0')}
RUNS = ROOT/'runs'
CACHE = {}


def get_model(model, seed):
    if model == 'lr':
        return LogisticRegression(max_iter=2000, random_state=seed)
    if model == 'lgb':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150, learning_rate=.05, num_leaves=15,
                              n_jobs=1, random_state=seed, verbosity=-1)
    if model not in CACHE:
        path, digest = CHECKPOINT[model]
        path = WEIGHTS/path
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f'unexpected weight digest {path}')
        if model == 'pfn':
            from tabpfn import TabPFNClassifier
            obj = TabPFNClassifier(model_path=path, n_estimators=4, device='cuda',
                                   balance_probabilities=False)
        else:
            from tabicl import TabICLClassifier
            class LocalICL(TabICLClassifier):
                def _load_model(self):
                    # The library reloads the identical frozen weights on each fit.
                    # Only cache weights. Every fit regenerates its data transforms.
                    if not hasattr(self, 'model_'):
                        super()._load_model()
            obj = LocalICL(model_path=path, n_estimators=4, device='cuda',
                           n_jobs=1, allow_auto_download=False, kv_cache=False)
        CACHE[model] = obj
    return CACHE[model].set_params(random_state=seed)


def predict(model, seed, a, b, y):
    m = get_model(model, seed)
    m.fit(a, y)
    p = m.predict_proba(b if model != 'lgb' else pd.DataFrame(b, columns=m.feature_name_))
    if not (np.array_equal(m.classes_, [0,1]) and np.isfinite(p).all()
            and p.min() >= 0 and p.max() <= 1 and np.allclose(p.sum(axis=1), 1, atol=1e-5)):
        raise RuntimeError('invalid probabilities')
    return p[:,1].astype(float)


def unit(x, y, fit, test, seed, models):
    yy = y[fit]
    base = dict(train_idx=fit, test_idx=test, y_train=yy, y_test=y[test])
    for model in models:
        base[model+'_oof'] = np.full(len(fit), np.nan)
    base['fold'] = np.full(len(fit), -1)
    for i,(tr, va) in enumerate(folds(yy,seed)):
        a, b = encode(x, fit[tr], fit[va])
        base['fold'][va] = i
        for model in models:
            base[model+'_oof'][va] = predict(model, seed, a, b, yy[tr])
    a, b = encode(x, fit, test)
    for model in models:
        if not np.isfinite(base[model+'_oof']).all():
            raise RuntimeError('incomplete OOF')
        base[model+'_test'] = predict(model, seed, a, b, yy)
    return base


def fingerprint(models):
    packages = ['numpy','pandas','pyarrow','scikit-learn','scipy']
    if 'pfn' in models or 'icl' in models:
        packages += ['torch','tabicl','tabpfn']
    if 'lgb' in models:
        packages += ['lightgbm']
    return json.dumps(dict(packages={p:version(p) for p in packages},
        code={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest()
              for f in ['protocol.py','runner.py','fetch.py']},
        checkpoints={m:CHECKPOINT[m] for m in models if m in CHECKPOINT},
        models=models),sort_keys=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel', choices=['dev','external','all'],default='dev')
    ap.add_argument('--ids',type=int,nargs='+')
    ap.add_argument('--seeds',type=int,nargs='+',default=SEEDS)
    ap.add_argument('--models',choices=MODELS,nargs='+',default=MODELS)
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--tag',default='core')
    args=ap.parse_args()
    df=pd.read_csv(ROOT/'panel.csv',keep_default_na=False)
    df=df[df.reason=='']
    if args.panel!='all':
        df=df[df.panel==args.panel]
    if args.ids:
        df=df[df.id.isin(args.ids)]
    if df.empty or not 0<=args.shard<args.shards:
        ap.error('no data or invalid shard')
    conf=fingerprint(args.models)
    root=RUNS/args.tag
    root.mkdir(parents=True,exist_ok=True)
    errors=[]
    for row in list(df.itertuples())[args.shard::args.shards]:
        x,y,info=load(row.id)
        if info['sha256']!=row.sha256 or info['meta_sha256']!=row.meta_sha256:
            raise ValueError('input changed')
        for seed in args.seeds:
            arms,test=outer(y,seed)
            for arm, fit in arms.items():
                path=root/f'{row.id}_{seed}_{arm}.npz'
                if path.exists():
                    with np.load(path) as old:
                        if old['config'].item()!=conf or old['sha256'].item()!=row.sha256:
                            raise RuntimeError(f'stale result {path}, choose new tag')
                    continue
                begin=time.monotonic()
                try:
                    saved=unit(x,y,fit,test,seed,args.models)
                    tmp=path.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,**saved,config=conf,sha256=row.sha256,
                                        meta_sha256=row.meta_sha256)
                    tmp.replace(path)
                    print(path.name,round(time.monotonic()-begin,2),flush=True)
                except Exception:
                    traceback.print_exc()
                    errors.append(path.name)
                    break
            if errors and errors[-1].startswith(f'{row.id}_'):
                break
    if errors:
        raise SystemExit(f'failed: {errors}')


if __name__=='__main__':
    main()

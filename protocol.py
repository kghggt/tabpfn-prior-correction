"""Feature-blind panel bookkeeping and paired outer/inner splits."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from fetch import CACHE, ROOT, DEV, EXTERNAL, source

SEEDS = (101, 203, 307, 409, 503)
MODELS = ('pfn', 'icl', 'lr', 'lgb')
MAX_TRAIN, MAX_TEST = 800, 600


def load(did):
    m = json.loads((CACHE/f'{did}.json').read_text())['data_set_description']
    target = m['default_target_attribute']
    path = CACHE/f'{did}.pq'
    d = pd.read_parquet(path).dropna(subset=[target])
    y = d.pop(target)
    for field in ('ignore_attribute', 'row_id_attribute'):
        names = m.get(field, [])
        d = d.drop(columns=[names] if isinstance(names, str) else names, errors='ignore')
    # Remove repeated feature vectors before drawing splits. Use neither class
    # frequency nor label agreement to choose the retained record.
    keep = ~d.duplicated()
    d, y = d[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    levels = y.astype(str).value_counts()
    if len(levels) != 2:
        raise ValueError('not binary')
    pos = levels.index[-1]
    y = (y.astype(str) == pos).to_numpy(dtype=int)
    for c in d:
        if pd.api.types.is_numeric_dtype(d[c]):
            d[c] = d[c].astype(float).replace([np.inf, -np.inf], np.nan)
        else:
            d[c] = d[c].astype('string').fillna('__NA__').astype(object)
    info = dict(id=did, dataset=m['name'], source=source(did),
                panel='dev' if did in DEV else 'external', target=target, positive=pos,
                rows=len(y), positives=int(y.sum()), features=d.shape[1],
                removed=int((~keep).sum()), license=m.get('licence','unspecified'),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                meta_sha256=hashlib.sha256((CACHE/f'{did}.json').read_bytes()).hexdigest())
    return d, y, info


def encode(frame, fit, query):
    # Explicit lists of object columns. Pandas category codes would retain
    # unseen levels even after slicing a categorical array.
    num = list(frame.select_dtypes(include='number'))
    cat = [c for c in frame if c not in num]
    prep = ColumnTransformer([
        ('num', make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True),
                              StandardScaler()), num),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False,
                              max_categories=16), cat)])
    a = prep.fit_transform(frame.iloc[fit])
    b = prep.transform(frame.iloc[query])
    return a.astype('float32'), b.astype('float32')


def outer(y, seed):
    pool, test = train_test_split(np.arange(len(y)), stratify=y, test_size=.30,
                                  random_state=seed)
    if len(test) > MAX_TEST:
        test, _ = train_test_split(test, stratify=y[test], train_size=MAX_TEST,
                                   random_state=seed+1)
    rng = np.random.default_rng(seed+2)
    neg, pos = (rng.permutation(pool[y[pool] == c]) for c in [0, 1])
    size = 20 * min(MAX_TRAIN//20, len(neg)//19, len(pos))
    # Equal budget on the paired arms. Natural-only for very rare tables
    # where 5% is not a reduction or the exact budget is inadequate.
    paired = y[pool].mean() >= .10 and size >= 200
    n = size if paired else min(MAX_TRAIN, len(pool))
    k = round(n*y[pool].mean())
    counts = {'natural': k}
    if paired:
        counts['five'] = n//20
    arms = {}
    for arm, count in counts.items():
        fit = np.random.default_rng(seed+3).permutation(
            np.r_[neg[:n-count], pos[:count]])
        if len(fit) != n or len(np.intersect1d(fit, test)):
            raise RuntimeError('invalid outer split')
        arms[arm] = fit
    return arms, test


def folds(y, seed):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed+4)
    return list(cv.split(np.zeros(len(y)), y))


def screen(did):
    try:
        x, y, info = load(did)
    except (FileNotFoundError, KeyError, ValueError) as e:
        return dict(id=did, reason=str(e))
    reason = ''
    if len(y) < 300 or y.sum() < 35:
        reason = 'fewer than 300 unique rows or 35 positives'
    elif x.shape[1] > 100 or x.shape[1] < 2:
        reason = 'feature count outside 2..100'
    else:
        designs = []
        for seed in SEEDS:
            arms, test = outer(y, seed)
            designs.append(tuple(arms))
            if y[test].sum() < 8 or any(y[idx].sum() < 10 for idx in arms.values()):
                reason = 'fewer than 8 test or 10 context positives'
            if any(encode(x, idx, test)[0].shape[1] > 180 for idx in arms.values()):
                reason = 'more than 180 encoded features'
        if len(set(designs)) != 1:
            reason = 'arm eligibility changes with seed'
        info['paired'] = 'five' in arms
    info['reason'] = reason
    return info


if __name__ == '__main__':
    df = pd.DataFrame([screen(i) for i in DEV + EXTERNAL])
    df.to_csv(ROOT/'cache'/'screen.csv',index=False)
    print(df[['id','dataset','rows','positives','paired','reason']].to_string(index=False))

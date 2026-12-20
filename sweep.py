"""Follow-up experiment. Keep every training size at exactly 500."""
import argparse
import hashlib
import json
import numpy as np
from sklearn.model_selection import train_test_split

from analyze import panel
from protocol import ROOT, SEEDS, MODELS, load, outer

RATES = (1,2,5,10,20)
OUT = ROOT/'runs'/'sweep'
N = 500

def contexts(y,seed):
    pool,_ = train_test_split(np.arange(len(y)), stratify=y, test_size=.30,random_state=seed)
    _,test=outer(y,seed)
    rng=np.random.default_rng(seed+2)
    neg,pos=(rng.permutation(pool[y[pool]==c]) for c in (0,1))
    if len(neg)<495 or len(pos)<100:
        return {},test
    return {r:np.random.default_rng(seed+3).permutation(
            np.r_[neg[:N-5*r],pos[:5*r]]) for r in RATES},test

def candidates():
    df=panel()
    return df[(df.panel=='external') & df.paired]

def inputs(row):
    x,y,info=load(row.id)
    if info['sha256']!=row.sha256 or info['meta_sha256']!=row.meta_sha256:
        raise ValueError('data changed')
    return x,y,{s:contexts(y,s) for s in SEEDS}

def digest():
    return hashlib.sha256((ROOT/'sweep.py').read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    ap.add_argument('--list',action='store_true')
    a=ap.parse_args()
    if not 0<=a.shard<a.shards: ap.error('bad shard')
    if not a.list:
        from runner import fingerprint,unit
        from fast import free_memory,InferenceManager
        InferenceManager.get_available_gpu_memory=free_memory
        conf=fingerprint(MODELS)
        OUT.mkdir(parents=True,exist_ok=True)
    for row in list(candidates().itertuples())[a.shard::a.shards]:
        x,y,splits=inputs(row)
        if not all(g for g,t in splits.values()): continue
        if a.list:
            print(row.id,row.source)
            continue
        for s,(arms,test) in splits.items():
            for r,fit in arms.items():
                path=OUT/f'{row.id}_{s}_{r}.npz'
                if path.exists():
                    with np.load(path) as f:
                        assert f['config'].item()==conf and f['sweep'].item()==digest()
                        assert f['sha256'].item()==row.sha256
                    continue
                d=unit(x,y,fit,test,s,MODELS)
                tmp=path.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,**d,config=conf,sha256=row.sha256,
                                    meta_sha256=row.meta_sha256,sweep=digest())
                tmp.replace(path)
                print(path.name,flush=True)
if __name__=='__main__': main()

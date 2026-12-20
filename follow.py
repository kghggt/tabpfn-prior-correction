"""Fit the follow-up sample after locking its input manifest."""
import argparse
import numpy as np
import pandas as pd
from protocol import ROOT,MODELS,SEEDS,load,outer
OUT=ROOT/'runs'/'follow'

def sample():
    df=pd.read_csv(ROOT/'followup.csv',keep_default_na=False,dtype={'source':str})
    rows=df[df.reason.eq('')].copy()
    assert rows.paired.astype(str).eq('True').all() and rows.source.is_unique
    return rows

if __name__=='__main__':
    from fast import free_memory,InferenceManager
    from runner import fingerprint,unit
    ap=argparse.ArgumentParser()
    ap.add_argument('--shard',type=int,default=0)
    ap.add_argument('--shards',type=int,default=1)
    a=ap.parse_args()
    assert 0<=a.shard<a.shards
    InferenceManager.get_available_gpu_memory=free_memory
    conf=fingerprint(MODELS)
    OUT.mkdir(parents=True,exist_ok=True)
    for row in list(sample().itertuples())[a.shard::a.shards]:
        x,y,info=load(row.id)
        assert info['sha256']==row.sha256 and info['meta_sha256']==row.meta_sha256
        for seed in SEEDS:
            arms,test=outer(y,seed)
            path=OUT/f'{row.id}_{seed}_five.npz'
            if path.exists():
                with np.load(path) as z:
                    assert z['config'].item()==conf and z['sha256'].item()==row.sha256
                continue
            d=unit(x,y,arms['five'],test,seed,MODELS)
            tmp=path.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,**d,config=conf,sha256=row.sha256,meta_sha256=row.meta_sha256)
            tmp.replace(path)
            print(path.name,flush=True)

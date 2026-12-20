"""Check reported aggregates and sensitivity analyses without GPU or original data."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

from analyze import ROOT, panel, expected, tables
from protocol import MODELS
from secondary import secondary
from exploratory import extra


def verify():
    root = ROOT/'results'
    df = pd.read_csv(root/'scores.csv',dtype={'source':str},float_precision='round_trip')
    cells={(r.id,seed,arm,m) for r,seed,arm in expected(panel()) for m in MODELS}
    key=list(zip(df.id,df.seed,df.arm,df.model))
    if len(key)!=len(cells) or set(key)!=cells:
        raise ValueError('incomplete or duplicated result keys')
    if not np.isfinite(df.select_dtypes('number').to_numpy()).all():
        raise ValueError('non-finite result')
    with tempfile.TemporaryDirectory() as tmp:
        dest=Path(tmp)
        tables(df,dest)
        secondary(df,dest)
        extra(dest)
        for f in sorted(dest.glob('*.csv')):
            ref=pd.read_csv(root/f.name,dtype={'source':str})
            rep=pd.read_csv(f,dtype={'source':str})
            pd.testing.assert_frame_equal(ref,rep,atol=1e-11,rtol=1e-11)
            print(f.name,'OK')
    print(len(df),'complete model cells')


if __name__=='__main__':
    verify()

"""Single-thread matched kernels, including common score sorting in each timer."""
import ctypes as ct
import subprocess,tempfile
import numpy as np
import pandas as pd
from time import perf_counter_ns
from pathlib import Path
from protocol import ROOT
from interval import grid
from decisions import partitions

def run(library):
    f=ct.CDLL(str(library)).bench
    arr=lambda dt:np.ctypeslib.ndpointer(dtype=dt,ndim=1,flags='C_CONTIGUOUS')
    f.argtypes=[ct.c_int,ct.c_int,arr('int32'),arr('int32'),arr('float64'),
                ct.c_int,ct.c_int,ct.c_int,arr('float64')]
    f.restype=ct.c_int
    ps=grid(256).ravel()
    df=pd.read_csv(ROOT/'results'/'follow_cells.csv',float_precision='round_trip')
    rows=[]
    for i,r in enumerate(df[df.model.isin(['pfn','icl'])].itertuples()):
        with np.load(ROOT/'runs'/'follow'/f'{r.id}_{r.seed}_five.npz') as z:
            y=z['y_train'];o=z[r.model+'_oof']
        def call(mode):
            c,t,v=partitions(y,o)
            tp=np.rint(t*y.sum()).astype('int32')
            fp=np.rint(v*(len(y)-y.sum())).astype('int32')
            ix=f(mode,len(c),tp,fp,c,1,10,20,ps)
            assert ix>=0
            return c[ix]
        for mode in np.random.default_rng(i).permutation(3):
            mode=int(mode)
            assert call(mode)==r.cut_R
            runs=[]
            for j in range(11):
                start=perf_counter_ns()
                result=call(mode)
                runs.append((perf_counter_ns()-start)/1e6)
                assert result==r.cut_R
            rows.append(dict(id=r.id,seed=r.seed,model=r.model,method=['endpoints','certified','grid257'][mode],ms=np.median(runs)))
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'results'/'native_timing.csv',index=False)
    print(table.groupby('method').ms.median())

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as d:
        lib=Path(d)/'cert.so'
        subprocess.run(['g++','-std=c++17','-O3','-fPIC','-shared',str(ROOT/'cert_bench.cpp'),'-o',str(lib)],check=True)
        run(lib)

"""Post-selection certificate for a continuous minimax action.
A grid suggests one witness (prevalence, competitor) against each rival.
Only integer arithmetic is used to validate these witnesses and the final bound.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
import numpy as np
import pandas as pd
from protocol import ROOT
from interval import grid
from decisions import macro
from certified import count_menu, certify

RES=ROOT/'results'

def check(y, scores, cut, lo, hi, k=256, max_depth=12):
    cuts,counts=count_menu(y,scores)
    i,=np.flatnonzero(cuts==cut)
    P,N=counts[0]
    assert counts[-1]==(0,0)
    for col,label in enumerate([1,0]):
        vals=np.sort(scores[y==label].astype(float))
        expected=len(vals)-np.searchsorted(vals,cuts,side='right')
        np.testing.assert_array_equal(expected,[pair[col] for pair in counts])
    a,b=F(str(lo)),F(str(hi))
    ps=grid(k,float(a),float(b))
    r=np.asarray(counts)/[P,N]
    curves=macro(r[:,0],r[:,1],ps)
    winners=np.argmax(curves,axis=1)
    points=np.argmax(curves.max(axis=1,keepdims=True)-curves,axis=0)

    def value(j,p):
        tp,fp=counts[j]
        u,v=p.numerator*N,(p.denominator-p.numerator)*P
        hit,correct,errors=u*tp,v*(N-fp),u*(P-tp)+v*fp
        return F(hit,2*hit+errors)+F(correct,2*correct+errors)

    lower=[]
    for j,idx in enumerate(points):
        p=a if idx==0 else b if idx==k else F(str(ps[idx,0]))
        assert a<=p<=b
        lower.append(value(winners[idx],p)-value(j,p))
    target=min(val for j,val in enumerate(lower) if j!=i)
    if target<=lower[i]:
        return None
    bound=(target+lower[i])/2
    for level in range(max_depth+1):
        if certify(counts,i,bound,a,b,level):
            return dict(partitions=len(counts),witness_grid=k+1,depth=level,
                        selected_lower=float(lower[i]),selected_upper=float(bound),
                        rival_lower=float(target),margin=float(target-bound))
    return None

def jobs():
    for row in pd.read_csv(RES/'fallback.csv',float_precision='round_trip').itertuples():
        yield 'follow',str(row.id),row.seed,'five',row.model,row.x,row.cut,row.lo,row.hi
    df=pd.read_csv(RES/'temporal_cells.csv',float_precision='round_trip')
    for row in df[df.source_certificate=='grid'].itertuples():
        yield 'temporal',row.task,row.seed,row.arm,row.model,-1,row.cut_R,.05,.50

def run():
    results=[]
    for tag,task,seed,arm,model,x,cut,lo,hi in jobs():
        with np.load(ROOT/'runs'/tag/f'{task}_{seed}_{arm}.npz') as z:
            evidence=check(z['y_train'],z[model+'_oof'],cut,lo,hi)
        if evidence is None: raise ValueError(f'No strict certificate for {task} {seed} {model} {x}')
        results.append(dict(panel=tag,task=task,seed=seed,arm=arm,model=model,x=x,
                            cut=cut,lo=lo,hi=hi,**evidence))
    return pd.DataFrame(results)

def verify(d):
    expected=pd.DataFrame(jobs(),columns=['panel','task','seed','arm','model','x','cut','lo','hi'])
    pd.testing.assert_frame_equal(d[expected.columns],expected,check_exact=True)
    assert not d.duplicated(list(expected.columns[:6])).any()
    assert (d.selected_lower<=d.selected_upper).all()
    assert (d.selected_upper<d.rival_lower).all()
    assert d.depth.between(0,12).all() and d.witness_grid.eq(257).all()
    np.testing.assert_allclose(d.rival_lower-d.selected_upper,d.margin,rtol=1e-11,atol=1e-16)
    print(d.groupby('panel').agg(cases=('margin','size'),minimum_margin=('margin','min'),
                                maximum_depth=('depth','max')))

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--verify',action='store_true',help='Check archived bound inequalities only')
    path=RES/'rival_bounds.csv'
    if not parser.parse_args().verify:
        out=run()
        verify(out)
        out.to_csv(path,index=False)
    verify(pd.read_csv(path,dtype={'task':str},float_precision='round_trip'))
